//! `candle` の Whisper で日本語を認識する認識器。
//! candle-examples の whisper の例(MIT / Apache-2.0)を土台に、日本語固定・タイムスタンプつき・
//! 温度を指定して 1 窓(30 秒以内)ずつ認識する形にした。

use crate::{RawSegment, Recognizer, SAMPLE_RATE};
use anyhow::{anyhow, bail, Context, Result};
use candle_core::{Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::whisper::{self as m, audio, Config};
use clap::ValueEnum;
use rand::distr::weighted::WeightedIndex;
use rand::distr::Distribution;
use rand::SeedableRng;
use tokenizers::Tokenizer;

/// 1 つ目のタイムスタンプに許す最大の位置(0.02 秒単位。Whisper の既定の 1 秒)。
const MAX_INITIAL_TIMESTAMP_INDEX: u32 = 50;
/// 温度つきの案を作るときの乱数の種(同じ入力なら同じ案が出る)。
const SEED: u64 = 299_792_458;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum ModelSize {
    Tiny,
    Base,
    Small,
}

impl ModelSize {
    /// (Hugging Face のモデル名, revision)。revision は candle の例と同じ。
    pub fn repo(self) -> (&'static str, &'static str) {
        match self {
            ModelSize::Tiny => ("openai/whisper-tiny", "main"),
            ModelSize::Base => ("openai/whisper-base", "refs/pr/22"),
            ModelSize::Small => ("openai/whisper-small", "main"),
        }
    }
}

/// モデルのファイルを取得する(初回だけネットに出る。キャッシュ済みなら出ない)。
fn fetch_model_files(size: ModelSize) -> Result<(std::path::PathBuf, std::path::PathBuf, std::path::PathBuf)> {
    use hf_hub::api::sync::Api;
    use hf_hub::{Repo, RepoType};
    let (id, revision) = size.repo();
    let api = Api::new().map_err(|e| anyhow!("Hugging Face の準備に失敗: {e}"))?;
    let repo = api.repo(Repo::with_revision(id.to_string(), RepoType::Model, revision.to_string()));
    let get = |file: &str| -> Result<std::path::PathBuf> {
        repo.get(file).map_err(|e| anyhow!("モデルの取得に失敗({id} の {file}): {e}"))
    };
    Ok((get("config.json")?, get("tokenizer.json")?, get("model.safetensors")?))
}

fn pick_device() -> Result<Device> {
    #[cfg(feature = "metal")]
    {
        Ok(Device::new_metal(0)?)
    }
    #[cfg(not(feature = "metal"))]
    {
        Ok(Device::Cpu)
    }
}

/// 特別なトークンの番号。
#[derive(Debug, Clone, Copy)]
pub struct TokenIds {
    pub sot: u32,
    pub language: u32,
    pub transcribe: u32,
    pub eot: u32,
    pub no_timestamps: u32,
}

impl TokenIds {
    /// 最初のタイムスタンプのトークン(0.00 秒)。
    pub fn timestamp_begin(&self) -> u32 {
        self.no_timestamps + 1
    }
}

fn token_id(tok: &Tokenizer, t: &str) -> Result<u32> {
    tok.token_to_id(t).ok_or_else(|| anyhow!("トークンが見つかりません: {t}"))
}

pub struct WhisperRecognizer {
    model: m::model::Whisper,
    tokenizer: Tokenizer,
    config: Config,
    mel_filters: Vec<f32>,
    device: Device,
    ids: TokenIds,
    rng: rand::rngs::StdRng,
}

impl WhisperRecognizer {
    pub fn load(size: ModelSize) -> Result<Self> {
        let (config_path, tokenizer_path, weights_path) = fetch_model_files(size)?;
        let config: Config = serde_json::from_str(&std::fs::read_to_string(config_path)?)
            .context("config.json を読めません")?;
        let tokenizer = Tokenizer::from_file(tokenizer_path).map_err(|e| anyhow!("{e}"))?;
        if config.num_mel_bins != 80 {
            bail!("未対応のモデルです(mel {} 本)", config.num_mel_bins);
        }
        let mel_bytes = include_bytes!("../assets/melfilters80.bytes");
        let mut mel_filters = vec![0f32; mel_bytes.len() / 4];
        <byteorder::LittleEndian as byteorder::ByteOrder>::read_f32_into(mel_bytes, &mut mel_filters);
        let device = pick_device()?;
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights_path], m::DTYPE, &device)? };
        let model = m::model::Whisper::load(&vb, config.clone())?;
        let ids = TokenIds {
            sot: token_id(&tokenizer, m::SOT_TOKEN)?,
            language: token_id(&tokenizer, "<|ja|>")?,
            transcribe: token_id(&tokenizer, m::TRANSCRIBE_TOKEN)?,
            eot: token_id(&tokenizer, m::EOT_TOKEN)?,
            no_timestamps: token_id(&tokenizer, m::NO_TIMESTAMPS_TOKEN)?,
        };
        Ok(Self {
            model,
            tokenizer,
            config,
            mel_filters,
            device,
            ids,
            rng: rand::rngs::StdRng::seed_from_u64(SEED),
        })
    }

    /// 1 窓分の mel を、温度 `t` で復号してトークン列を得る(タイムスタンプつき)。
    fn decode(&mut self, mel: &Tensor, t: f64) -> Result<Vec<u32>> {
        let audio_features = self.model.encoder.forward(mel, true)?;
        let sample_len = self.config.max_target_positions / 2;
        let mut tokens = vec![self.ids.sot, self.ids.language, self.ids.transcribe];
        let prompt_len = tokens.len();
        for i in 0..sample_len {
            let tokens_t = Tensor::new(tokens.as_slice(), mel.device())?.unsqueeze(0)?;
            let ys = self.model.decoder.forward(&tokens_t, &audio_features, i == 0)?;
            let (_, seq_len, _) = ys.dims3()?;
            let logits = self
                .model
                .decoder
                .final_linear(&ys.i((..1, seq_len - 1..))?)?
                .i(0)?
                .i(0)?;
            let mut logits: Vec<f32> = logits.to_vec1()?;
            for &s in &self.config.suppress_tokens {
                if let Some(l) = logits.get_mut(s as usize) {
                    *l = f32::NEG_INFINITY;
                }
            }
            apply_timestamp_rules(&mut logits, &tokens, prompt_len, &self.ids);
            let next = if t > 0.0 {
                let probs = softmax(&logits.iter().map(|l| l / t as f32).collect::<Vec<_>>());
                let dist = WeightedIndex::new(&probs)?;
                dist.sample(&mut self.rng) as u32
            } else {
                logits
                    .iter()
                    .enumerate()
                    .max_by(|(_, u), (_, v)| u.total_cmp(v))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(self.ids.eot)
            };
            tokens.push(next);
            if next == self.ids.eot || tokens.len() > self.config.max_target_positions {
                break;
            }
        }
        Ok(tokens[prompt_len..].to_vec())
    }
}

impl Recognizer for WhisperRecognizer {
    fn recognize(&mut self, pcm: &[f32], temperature: f64) -> Result<Vec<RawSegment>> {
        let mel = audio::pcm_to_mel(&self.config, pcm, &self.mel_filters);
        let n_mel = self.config.num_mel_bins;
        let frames = mel.len() / n_mel;
        let mel = Tensor::from_vec(mel, (1, n_mel, frames), &self.device)?;
        // 呼び出し側が 30 秒以内に切って渡す。念のため窓の上限で切る。
        let frames = frames.min(m::N_FRAMES);
        let mel = mel.narrow(2, 0, frames)?;
        let tokens = self.decode(&mel, temperature)?;
        let total_secs = pcm.len() as f64 / SAMPLE_RATE as f64;
        let tok = &self.tokenizer;
        Ok(tokens_to_segments(&tokens, &self.ids, total_secs, &|ts: &[u32]| {
            tok.decode(ts, true).unwrap_or_default()
        }))
    }
}

fn softmax(v: &[f32]) -> Vec<f32> {
    let max = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = v.iter().map(|x| (x - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.into_iter().map(|x| x / sum).collect()
}

/// Whisper のタイムスタンプの決まり(対になる・戻らない・最初は 1 秒以内・
/// 時刻の確率の合計が文字より大きければ時刻を出す)を、logits に当てる。
/// `prompt_len` は `tokens` の頭の、プロンプト(sot・言語・タスク)の数。
pub fn apply_timestamp_rules(logits: &mut [f32], tokens: &[u32], prompt_len: usize, ids: &TokenIds) {
    let ts_begin = ids.timestamp_begin() as usize;
    let vocab = logits.len();
    let neg = f32::NEG_INFINITY;
    // 時刻のトークンがどれも無いモデルなら何もしない
    if ts_begin >= vocab {
        return;
    }
    // 文章を作る前に、no_timestamps は常に出さない
    if (ids.no_timestamps as usize) < vocab {
        logits[ids.no_timestamps as usize] = neg;
    }
    let sampled = &tokens[prompt_len.min(tokens.len())..];
    let is_ts = |t: u32| t as usize >= ts_begin;
    if let Some(&last) = sampled.last() {
        let last_ts = is_ts(last);
        let pen_ts = sampled.len() >= 2 && is_ts(sampled[sampled.len() - 2]);
        if last_ts {
            if pen_ts {
                // 時刻は対。対になったあとは文字
                logits[ts_begin..].iter_mut().for_each(|l| *l = neg);
            } else {
                // 対の片方だけ出たあとは、時刻か終わり(文字は出さない)
                logits[..(ids.eot as usize).min(vocab)].iter_mut().for_each(|l| *l = neg);
            }
        }
        // 時刻は戻らない
        if let Some(&last_stamp) = sampled.iter().rev().find(|&&t| is_ts(t)) {
            let floor = if last_ts && !pen_ts { last_stamp } else { last_stamp + 1 } as usize;
            let floor = floor.min(vocab);
            if floor > ts_begin {
                logits[ts_begin..floor].iter_mut().for_each(|l| *l = neg);
            }
        }
    }
    // 最初は時刻から、しかも先頭から 1 秒以内
    if tokens.len() == prompt_len {
        logits[..ts_begin].iter_mut().for_each(|l| *l = neg);
        let last_allowed = ts_begin + MAX_INITIAL_TIMESTAMP_INDEX as usize;
        if last_allowed + 1 < vocab {
            logits[last_allowed + 1..].iter_mut().for_each(|l| *l = neg);
        }
    }
    // 時刻の確率の合計が、どの文字よりも大きいなら時刻を出す
    let log_probs = log_softmax(logits);
    let ts_lse = logsumexp(&log_probs[ts_begin..]);
    let max_text = log_probs[..ts_begin].iter().cloned().fold(neg, f32::max);
    if ts_lse > max_text {
        logits[..ts_begin].iter_mut().for_each(|l| *l = neg);
    }
}

fn logsumexp(v: &[f32]) -> f32 {
    let max = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    if max == f32::NEG_INFINITY {
        return f32::NEG_INFINITY;
    }
    max + v.iter().map(|x| (x - max).exp()).sum::<f32>().ln()
}

fn log_softmax(v: &[f32]) -> Vec<f32> {
    let lse = logsumexp(v);
    v.iter().map(|x| x - lse).collect()
}

/// 復号したトークン列(プロンプトを除く)を、時刻つきの区間にする。
/// `decode` は文字のトークンの並びを文にする。終わりの時刻が無い区間は `total_secs` までとする。
pub fn tokens_to_segments(
    tokens: &[u32],
    ids: &TokenIds,
    total_secs: f64,
    decode: &dyn Fn(&[u32]) -> String,
) -> Vec<RawSegment> {
    let ts_begin = ids.timestamp_begin();
    let secs = |t: u32| (t - ts_begin) as f64 * 0.02;
    let mut out = Vec::new();
    let mut text_tokens: Vec<u32> = Vec::new();
    let mut seg_start = 0.0;
    let flush = |text_tokens: &mut Vec<u32>, start: f64, end: f64, out: &mut Vec<RawSegment>| {
        if !text_tokens.is_empty() {
            let text = decode(text_tokens).trim().to_string();
            if !text.is_empty() {
                out.push(RawSegment { start, end: end.max(start), text });
            }
            text_tokens.clear();
        }
    };
    for &t in tokens {
        if t == ids.eot || t == ids.sot {
            continue;
        }
        if t >= ts_begin {
            let now = secs(t);
            if text_tokens.is_empty() {
                // 区間の頭の時刻
                seg_start = now;
            } else {
                flush(&mut text_tokens, seg_start, now, &mut out);
                seg_start = now;
            }
        } else {
            text_tokens.push(t);
        }
    }
    flush(&mut text_tokens, seg_start, total_secs, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // 偽の語彙: 0..9 が文字、10 = eot、11 = no_timestamps、12.. が時刻(0.00 秒から 0.02 秒ごと)。
    fn ids() -> TokenIds {
        TokenIds { sot: 100, language: 101, transcribe: 102, eot: 10, no_timestamps: 11 }
    }
    const VOCAB: usize = 12 + 1500;

    fn decode(ts: &[u32]) -> String {
        ts.iter().map(|t| char::from(b'a' + *t as u8)).collect()
    }

    #[test]
    fn segments_from_timestamped_tokens() {
        let ids = ids();
        let ts = |s: f64| 12 + (s / 0.02).round() as u32;
        // <0.00> あい <2.50> <2.50> う <4.00>
        let tokens = vec![ts(0.0), 0, 1, ts(2.5), ts(2.5), 2, ts(4.0), 10];
        let segs = tokens_to_segments(&tokens, &ids, 5.0, &decode);
        assert_eq!(
            segs,
            vec![
                RawSegment { start: 0.0, end: 2.5, text: "ab".into() },
                RawSegment { start: 2.5, end: 4.0, text: "c".into() },
            ]
        );
    }

    #[test]
    fn trailing_text_without_end_timestamp_runs_to_the_end_of_the_window() {
        let ids = ids();
        let tokens = vec![12 + 50, 0, 1, 10];
        let segs = tokens_to_segments(&tokens, &ids, 7.0, &decode);
        assert_eq!(segs, vec![RawSegment { start: 1.0, end: 7.0, text: "ab".into() }]);
        assert!(tokens_to_segments(&[10], &ids, 7.0, &decode).is_empty());
    }

    fn flat() -> Vec<f32> {
        vec![0.0; VOCAB]
    }

    #[test]
    fn first_token_must_be_an_early_timestamp() {
        let ids = ids();
        let mut l = flat();
        apply_timestamp_rules(&mut l, &[100, 101, 102], 3, &ids);
        assert!(l[..12].iter().all(|x| *x == f32::NEG_INFINITY));
        assert_eq!(l[12], 0.0);
        assert_eq!(l[12 + 50], 0.0);
        assert_eq!(l[12 + 51], f32::NEG_INFINITY);
    }

    #[test]
    fn timestamps_pair_up_and_never_go_back() {
        let ids = ids();
        let ts = |n: u32| 12 + n;
        // 文字のあとに時刻が 1 つだけ出た: 次は時刻か終わりで、文字は出ない。戻らない。
        let mut l = flat();
        apply_timestamp_rules(&mut l, &[100, 101, 102, ts(0), 3, ts(100)], 3, &ids);
        assert!(l[..10].iter().all(|x| *x == f32::NEG_INFINITY));
        assert!(l[10] > f32::NEG_INFINITY || l[ts(100) as usize] > f32::NEG_INFINITY);
        assert_eq!(l[ts(99) as usize], f32::NEG_INFINITY);
        assert!(l[ts(100) as usize] > f32::NEG_INFINITY);
        // 時刻が対になったあとは、時刻を出さない
        let mut l = flat();
        apply_timestamp_rules(&mut l, &[100, 101, 102, ts(0), 3, ts(100), ts(100)], 3, &ids);
        assert!(l[12..].iter().all(|x| *x == f32::NEG_INFINITY));
        // no_timestamps は常に出さない
        assert_eq!(l[11], f32::NEG_INFINITY);
    }

    #[test]
    fn timestamp_wins_when_its_total_probability_beats_any_single_character() {
        let ids = ids();
        let mut l = flat(); // 時刻は 1500 個あって、合計では文字 1 つより大きい
        apply_timestamp_rules(&mut l, &[100, 101, 102, 12, 3, 20], 3, &ids);
        assert!(l[..12].iter().all(|x| *x == f32::NEG_INFINITY));
    }

    #[test]
    fn softmax_sums_to_one() {
        let p = softmax(&[0.0, 1.0, f32::NEG_INFINITY]);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert_eq!(p[2], 0.0);
    }

    #[test]
    fn model_repos() {
        assert_eq!(ModelSize::Tiny.repo().0, "openai/whisper-tiny");
        assert_eq!(ModelSize::Base.repo().0, "openai/whisper-base");
        assert_eq!(ModelSize::Small.repo().0, "openai/whisper-small");
    }
}

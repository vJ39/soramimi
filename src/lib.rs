//! 手元の音声ファイルを「空耳っぽいカタカナ」にする道具(Python 版 `python/` の Rust 版)。
//!
//! 音声はこの PC の中だけで処理する。URL は受け取らない。曲名の検索や外部送信はしない。
//! 認識器は [`Recognizer`]、音の取り出しは [`AudioSource`] で差し替えられる(テストは偽物を渡す)。

pub mod audio;
pub mod text;
pub mod whisper;

use anyhow::{bail, Result};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::Path;

pub use audio::{AudioSource, FfmpegSource};

/// Whisper の 1 窓(秒)。長い区間はこの長さずつに切って認識する。
pub const WINDOW_SECS: f64 = 30.0;
/// 認識器に渡す音声の標本化周波数。
pub const SAMPLE_RATE: usize = 16_000;

const AUDIO_EXTS: &[&str] = &[
    "mp3", "wav", "m4a", "flac", "ogg", "aac", "opus", "wma", "mp4", "webm", "mka",
];

/// 認識器が返す 1 区間(開始・終了は、渡した音声の頭からの秒)。
#[derive(Debug, Clone, PartialEq)]
pub struct RawSegment {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// 音声(16kHz モノラル f32、長さは 30 秒以内)を日本語の文にする認識器。
pub trait Recognizer {
    fn recognize(&mut self, pcm: &[f32], temperature: f64) -> Result<Vec<RawSegment>>;
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Candidate {
    pub text: String,
    pub chars: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    pub candidates: Vec<Candidate>,
}

/// `--start` / `--end` を検査して、実際に使う (開始, 終了) 秒を返す。
pub fn clip_range(start: Option<f64>, end: Option<f64>, duration: f64) -> Result<(f64, f64)> {
    let s = start.unwrap_or(0.0);
    let e = end.unwrap_or(duration);
    if !s.is_finite() || !e.is_finite() || s < 0.0 || e < 0.0 {
        bail!("秒は 0 以上にしてください");
    }
    if s >= duration {
        bail!("--start が音声の長さ以上です");
    }
    let e = e.min(duration);
    if e <= s {
        bail!("--end は --start より後にしてください");
    }
    Ok((s, e))
}

/// 区間を 30 秒ずつに切る。最後の端数が極端に短い(0.1 秒未満)ときは捨てる。
pub fn windows(start: f64, end: f64) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    let mut a = start;
    while a < end - 0.1 {
        let b = (a + WINDOW_SECS).min(end);
        out.push((a, b));
        a = b;
    }
    out
}

/// 案の温度の並び(最初は 0、あとは 0.3 ずつ)。
pub fn temperatures(candidates: usize) -> Vec<f64> {
    let n = candidates.max(1);
    (0..n)
        .map(|i| if i == 0 { 0.0 } else { (0.3 * i as f64 * 10.0).round() / 10.0 })
        .collect()
}

/// ローカルの音声ファイルだけ受け付ける。URL は断る。
pub fn validate_input_path(arg: &str) -> Result<()> {
    if text::looks_like_url(arg) {
        bail!("URL は使えません。手元の音声ファイルのパスを渡してください");
    }
    if !Path::new(arg).is_file() {
        bail!("ファイルが見つかりません: {arg}");
    }
    let ext = Path::new(arg)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_lowercase())
        .unwrap_or_default();
    if !AUDIO_EXTS.contains(&ext.as_str()) {
        bail!("音声ファイル(mp3 / wav / m4a / webm など)ではありません");
    }
    Ok(())
}

pub struct RunOptions {
    pub start: Option<f64>,
    pub end: Option<f64>,
    pub candidates: usize,
}

/// 区間ごとの空耳の案を返す。`reader` は漢字かなまじり文をカタカナの断片にする(差し替え可)。
pub fn run(
    source: &dyn AudioSource,
    recognizer: &mut dyn Recognizer,
    reader: &dyn Fn(&str) -> Vec<String>,
    opts: &RunOptions,
) -> Result<Vec<Segment>> {
    let duration = source.duration()?;
    let (s, e) = clip_range(opts.start, opts.end, duration)?;
    // key: 開始(0.1 秒単位)。開始が同じなら同じ区間の別案として束ねる。
    let mut by_seg: BTreeMap<i64, (f64, Vec<Candidate>)> = BTreeMap::new();
    for (a, b) in windows(s, e) {
        let pcm = source.pcm(a, b)?;
        if pcm.is_empty() {
            continue;
        }
        for temp in temperatures(opts.candidates) {
            for seg in recognizer.recognize(&pcm, temp)? {
                let start = a + seg.start;
                let end = (a + seg.end).min(b);
                let kana = text::normalize_reading(&reader(&seg.text));
                if kana.is_empty() {
                    continue;
                }
                let entry = by_seg
                    .entry((start * 10.0).round() as i64)
                    .or_insert_with(|| (end, Vec::new()));
                if !entry.1.iter().any(|c| c.text == kana) {
                    let chars = kana.chars().filter(|c| *c != ' ').count();
                    entry.1.push(Candidate { text: kana, chars });
                }
            }
        }
    }
    Ok(by_seg
        .into_iter()
        .map(|(k, (end, candidates))| Segment {
            start: k as f64 / 10.0,
            end: (end * 10.0).round() / 10.0,
            candidates,
        })
        .collect())
}

pub fn format_text(results: &[Segment]) -> String {
    let mut lines = Vec::new();
    for seg in results {
        let head = format!("{}-{}", text::format_time(seg.start), text::format_time(seg.end));
        for (i, c) in seg.candidates.iter().enumerate() {
            let lead = if i == 0 { head.clone() } else { " ".repeat(head.len()) };
            lines.push(format!("{lead}  {}  ({}字)", c.text, c.chars));
        }
    }
    lines.join("\n")
}

pub fn format_json(results: &[Segment]) -> String {
    serde_json::to_string_pretty(results).expect("serialize")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    struct FakeSource {
        duration: f64,
        calls: RefCell<Vec<(f64, f64)>>,
    }
    impl AudioSource for FakeSource {
        fn duration(&self) -> Result<f64> {
            Ok(self.duration)
        }
        fn pcm(&self, start: f64, end: f64) -> Result<Vec<f32>> {
            self.calls.borrow_mut().push((start, end));
            Ok(vec![0.0; 16])
        }
    }

    /// 温度ごとに決まった文を返す偽の認識器。
    struct FakeRecognizer {
        per_temp: Vec<Vec<RawSegment>>,
        temps_seen: Vec<f64>,
    }
    impl Recognizer for FakeRecognizer {
        fn recognize(&mut self, _pcm: &[f32], t: f64) -> Result<Vec<RawSegment>> {
            self.temps_seen.push(t);
            let i = (self.temps_seen.len() - 1) % self.per_temp.len();
            Ok(self.per_temp[i].clone())
        }
    }

    fn raw(start: f64, end: f64, t: &str) -> RawSegment {
        RawSegment { start, end, text: t.to_string() }
    }
    fn ident(t: &str) -> Vec<String> {
        vec![t.to_string()]
    }

    #[test]
    fn clip_range_defaults_and_clamps() {
        assert_eq!(clip_range(None, None, 30.0).unwrap(), (0.0, 30.0));
        assert_eq!(clip_range(Some(5.0), Some(12.0), 30.0).unwrap(), (5.0, 12.0));
        assert_eq!(clip_range(Some(5.0), Some(99.0), 30.0).unwrap(), (5.0, 30.0));
    }

    #[test]
    fn clip_range_rejects_bad_values() {
        assert!(clip_range(Some(10.0), Some(5.0), 30.0).is_err());
        assert!(clip_range(Some(-1.0), None, 30.0).is_err());
        assert!(clip_range(Some(40.0), None, 30.0).is_err());
        assert!(clip_range(Some(f64::NAN), None, 30.0).is_err());
    }

    #[test]
    fn windows_split_in_30_seconds() {
        assert_eq!(windows(0.0, 10.0), vec![(0.0, 10.0)]);
        assert_eq!(windows(0.0, 30.0), vec![(0.0, 30.0)]);
        assert_eq!(windows(5.0, 70.0), vec![(5.0, 35.0), (35.0, 65.0), (65.0, 70.0)]);
        // 極端に短い端数は捨てる
        assert_eq!(windows(0.0, 30.05), vec![(0.0, 30.0)]);
    }

    #[test]
    fn temperatures_start_at_zero_then_step() {
        assert_eq!(temperatures(0), vec![0.0]);
        assert_eq!(temperatures(1), vec![0.0]);
        assert_eq!(temperatures(4), vec![0.0, 0.3, 0.6, 0.9]);
    }

    #[test]
    fn validate_rejects_urls_before_touching_the_filesystem() {
        for bad in [
            "http://example.com/a.mp3",
            "https://x/y.wav",
            "HTTPS://x/y.wav",
            "ftp://x/a.mp3",
            "www.youtube.com/watch?v=1",
        ] {
            let err = validate_input_path(bad).unwrap_err().to_string();
            assert!(err.contains("URL"), "{bad}: {err}");
        }
    }

    #[test]
    fn validate_rejects_missing_and_wrong_ext_and_accepts_audio() {
        assert!(validate_input_path("/no/such/file.mp3").is_err());
        let dir = std::env::temp_dir().join(format!("soramimi-rs-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let txt = dir.join("a.txt");
        let webm = dir.join("A.WEBM");
        std::fs::write(&txt, b"x").unwrap();
        std::fs::write(&webm, b"x").unwrap();
        assert!(validate_input_path(txt.to_str().unwrap()).is_err());
        assert!(validate_input_path(webm.to_str().unwrap()).is_ok());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn run_collects_candidates_per_segment_and_counts_chars_without_spaces() {
        let source = FakeSource { duration: 20.0, calls: RefCell::new(vec![]) };
        let mut rec = FakeRecognizer {
            per_temp: vec![
                vec![raw(0.0, 2.5, "そらみみ"), raw(3.0, 5.0, "ことば")],
                vec![raw(0.04, 2.5, "ソラミミ"), raw(3.0, 5.0, "ことば")],
                vec![raw(0.0, 2.5, "そらみー")],
            ],
            temps_seen: vec![],
        };
        let opts = RunOptions { start: None, end: None, candidates: 3 };
        let res = run(&source, &mut rec, &ident, &opts).unwrap();
        assert_eq!(rec.temps_seen, vec![0.0, 0.3, 0.6]);
        assert_eq!(res.len(), 2);
        // 同じ読み(ひらがな→カタカナで一致)は 1 つにまとまり、違う読みは別案
        let texts: Vec<_> = res[0].candidates.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(texts, vec!["ソラミミ", "ソラミー"]);
        assert_eq!(res[0].candidates[0].chars, 4);
        assert_eq!(res[1].candidates.len(), 1);
        assert_eq!((res[1].start, res[1].end), (3.0, 5.0));
    }

    #[test]
    fn run_offsets_segments_by_window_and_clips_to_range() {
        let source = FakeSource { duration: 100.0, calls: RefCell::new(vec![]) };
        let mut rec = FakeRecognizer {
            per_temp: vec![vec![raw(1.0, 2.0, "あ")]],
            temps_seen: vec![],
        };
        let opts = RunOptions { start: Some(10.0), end: Some(75.0), candidates: 1 };
        let res = run(&source, &mut rec, &ident, &opts).unwrap();
        assert_eq!(*source.calls.borrow(), vec![(10.0, 40.0), (40.0, 70.0), (70.0, 75.0)]);
        let starts: Vec<f64> = res.iter().map(|s| s.start).collect();
        assert_eq!(starts, vec![11.0, 41.0, 71.0]);
    }

    #[test]
    fn run_skips_empty_readings_and_collapses_runaway_repeats() {
        let source = FakeSource { duration: 10.0, calls: RefCell::new(vec![]) };
        let long = "あい".repeat(40);
        let mut rec = FakeRecognizer {
            per_temp: vec![vec![raw(0.0, 1.0, "、。"), raw(2.0, 3.0, &long)]],
            temps_seen: vec![],
        };
        let opts = RunOptions { start: None, end: None, candidates: 1 };
        let res = run(&source, &mut rec, &ident, &opts).unwrap();
        assert_eq!(res.len(), 1);
        assert_eq!(res[0].candidates[0].text, "アイアイ");
    }

    #[test]
    fn run_propagates_range_errors() {
        let source = FakeSource { duration: 10.0, calls: RefCell::new(vec![]) };
        let mut rec = FakeRecognizer { per_temp: vec![vec![]], temps_seen: vec![] };
        let opts = RunOptions { start: Some(20.0), end: None, candidates: 1 };
        assert!(run(&source, &mut rec, &ident, &opts).is_err());
    }

    fn sample() -> Vec<Segment> {
        vec![
            Segment {
                start: 12.3,
                end: 15.8,
                candidates: vec![
                    Candidate { text: "カタカナノ ソラミミ".into(), chars: 9 },
                    Candidate { text: "アイウ".into(), chars: 3 },
                ],
            },
            Segment {
                start: 75.0,
                end: 76.0,
                candidates: vec![Candidate { text: "エオ".into(), chars: 2 }],
            },
        ]
    }

    #[test]
    fn text_output_matches_python_format() {
        let out = format_text(&sample());
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines[0], "00:12.3-00:15.8  カタカナノ ソラミミ  (9字)");
        // 2 案目は時刻の幅だけ空けて揃える
        assert_eq!(lines[1], format!("{}  アイウ  (3字)", " ".repeat("00:12.3-00:15.8".len())));
        assert_eq!(lines[2], "01:15.0-01:16.0  エオ  (2字)");
    }

    #[test]
    fn json_output_has_start_end_candidates_text_chars() {
        let v: serde_json::Value = serde_json::from_str(&format_json(&sample())).unwrap();
        let first = &v[0];
        assert_eq!(first["start"], 12.3);
        assert_eq!(first["end"], 15.8);
        assert_eq!(first["candidates"][0]["text"], "カタカナノ ソラミミ");
        assert_eq!(first["candidates"][0]["chars"], 9);
        assert_eq!(v.as_array().unwrap().len(), 2);
        // 日本語はエスケープせずそのまま出す
        assert!(format_json(&sample()).contains("ソラミミ"));
    }
}

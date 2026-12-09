//! 音の取り出し。`ffmpeg` を子プロセスで呼び、指定区間を 16kHz モノラルの f32 PCM にする
//! (.webm / Opus などを読むため)。

use anyhow::{bail, Context, Result};
use std::io::ErrorKind;
use std::process::Command;

/// 音声の長さと、区間ごとの PCM(16kHz モノラル f32)を返すもの。
pub trait AudioSource {
    fn duration(&self) -> Result<f64>;
    fn pcm(&self, start: f64, end: f64) -> Result<Vec<f32>>;
}

pub struct FfmpegSource {
    pub path: String,
    pub ffmpeg: String,
    pub ffprobe: String,
}

impl FfmpegSource {
    pub fn new(path: &str) -> Self {
        Self { path: path.to_string(), ffmpeg: "ffmpeg".into(), ffprobe: "ffprobe".into() }
    }
}

fn spawn_error(program: &str, e: std::io::Error) -> anyhow::Error {
    if e.kind() == ErrorKind::NotFound {
        anyhow::anyhow!(
            "{program} が見つかりません。ffmpeg を入れてください(Mac: brew install ffmpeg)"
        )
    } else {
        anyhow::anyhow!("{program} を起動できません: {e}")
    }
}

pub fn parse_duration(stdout: &str) -> Result<f64> {
    let v: f64 = stdout
        .trim()
        .parse()
        .with_context(|| format!("音声の長さを読めません: {:?}", stdout.trim()))?;
    if !v.is_finite() || v <= 0.0 {
        bail!("音声の長さが 0 です");
    }
    Ok(v)
}

/// ffmpeg の f32le(リトルエンディアン)の出力を f32 の列にする。
pub fn decode_f32le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

impl AudioSource for FfmpegSource {
    fn duration(&self) -> Result<f64> {
        let out = Command::new(&self.ffprobe)
            .args(["-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0"])
            .arg(&self.path)
            .output()
            .map_err(|e| spawn_error(&self.ffprobe, e))?;
        if !out.status.success() {
            bail!("音声を読めません: {}", String::from_utf8_lossy(&out.stderr).trim());
        }
        parse_duration(&String::from_utf8_lossy(&out.stdout))
    }

    fn pcm(&self, start: f64, end: f64) -> Result<Vec<f32>> {
        let out = Command::new(&self.ffmpeg)
            .args(["-v", "error", "-ss", &format!("{start:.3}"), "-t", &format!("{:.3}", end - start), "-i"])
            .arg(&self.path)
            .args(["-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"])
            .output()
            .map_err(|e| spawn_error(&self.ffmpeg, e))?;
        if !out.status.success() {
            bail!("ffmpeg が失敗しました: {}", String::from_utf8_lossy(&out.stderr).trim());
        }
        Ok(decode_f32le(&out.stdout))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_ffmpeg_says_how_to_install() {
        let src = FfmpegSource {
            path: "a.mp3".into(),
            ffmpeg: "soramimi-no-such-ffmpeg".into(),
            ffprobe: "soramimi-no-such-ffprobe".into(),
        };
        let e1 = src.duration().unwrap_err().to_string();
        assert!(e1.contains("見つかりません") && e1.contains("brew install ffmpeg"), "{e1}");
        let e2 = src.pcm(0.0, 1.0).unwrap_err().to_string();
        assert!(e2.contains("見つかりません") && e2.contains("brew install ffmpeg"), "{e2}");
    }

    #[test]
    fn duration_parsing() {
        assert_eq!(parse_duration("12.5\n").unwrap(), 12.5);
        assert!(parse_duration("N/A").is_err());
        assert!(parse_duration("0.0").is_err());
    }

    #[test]
    fn f32le_decoding_ignores_trailing_partial_sample() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&0.5f32.to_le_bytes());
        bytes.extend_from_slice(&(-1.0f32).to_le_bytes());
        bytes.push(7);
        assert_eq!(decode_f32le(&bytes), vec![0.5, -1.0]);
    }
}

use clap::Parser;
use soramimi_rs::whisper::{ModelSize, WhisperRecognizer};
use soramimi_rs::{format_json, format_text, run, validate_input_path, FfmpegSource, RunOptions};
use std::process::ExitCode;

/// 手元の音声ファイルを空耳っぽいカタカナにする(音声は外へ送らない)
#[derive(Parser, Debug)]
#[command(version, about)]
pub struct Cli {
    /// 手元の音声ファイルのパス(URL は不可)
    pub audio: String,
    /// 開始の時刻(22:00・1:02:03・1320 のどれでも)
    #[arg(long, value_parser = parse_time)]
    pub start: Option<f64>,
    /// 終了の時刻(22:30・1:02:33・1350 のどれでも)
    #[arg(long, value_parser = parse_time)]
    pub end: Option<f64>,
    /// モデル名(既定 tiny)
    #[arg(long, value_enum, default_value = "tiny")]
    pub model: ModelSize,
    /// 案の数(温度を変えて作る)
    #[arg(long, default_value_t = 1)]
    pub candidates: usize,
    /// JSON で出す
    #[arg(long)]
    pub json: bool,
}

/// 「分:秒」「時:分:秒」「秒」を秒にする。秒には小数も使える(例: 22:01.5)。
pub fn parse_time(s: &str) -> Result<f64, String> {
    let bad = || format!("時刻の書き方が違います: {s}(例: 22:00・1:02:03・1320)");
    let parts: Vec<&str> = s.trim().split(':').collect();
    if parts.is_empty() || parts.len() > 3 || parts.iter().any(|p| p.is_empty()) {
        return Err(bad());
    }
    let last = parts.len() - 1;
    let mut total = 0.0;
    for (i, p) in parts.iter().enumerate() {
        let v: f64 = if i == last {
            p.parse().map_err(|_| bad())?
        } else {
            if !p.chars().all(|c| c.is_ascii_digit()) {
                return Err(bad());
            }
            p.parse().map_err(|_| bad())?
        };
        if !v.is_finite() || v < 0.0 {
            return Err(bad());
        }
        // 時・分のあとの分・秒は 60 未満
        if i > 0 && v >= 60.0 {
            return Err(bad());
        }
        total = total * 60.0 + v;
    }
    Ok(total)
}

fn go(cli: &Cli) -> anyhow::Result<String> {
    validate_input_path(&cli.audio)?;
    if cli.candidates < 1 {
        anyhow::bail!("--candidates は 1 以上");
    }
    let source = FfmpegSource::new(&cli.audio);
    let opts = RunOptions { start: cli.start, end: cli.end, candidates: cli.candidates };
    // 先に長さと区間を確かめてから、重いモデルを読む。
    {
        use soramimi_rs::AudioSource;
        soramimi_rs::clip_range(opts.start, opts.end, source.duration()?)?;
    }
    let mut recognizer = WhisperRecognizer::load(cli.model)?;
    // 漢字のカタカナ読み(形態素解析)は付けていない。認識結果のかなだけ読みにする。
    let reader = |t: &str| vec![t.to_string()];
    let res = run(&source, &mut recognizer, &reader, &opts)?;
    Ok(if cli.json { format_json(&res) } else { format_text(&res) })
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match go(&cli) {
        Ok(out) => {
            println!("{out}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("エラー: {e}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_accepts_minutes_and_hours() {
        assert_eq!(parse_time("22:00"), Ok(1320.0));
        assert_eq!(parse_time("18:00"), Ok(1080.0));
        assert_eq!(parse_time("1:02:03"), Ok(3723.0));
        assert_eq!(parse_time("22:01.5"), Ok(1321.5));
        assert_eq!(parse_time("1320"), Ok(1320.0));
        assert_eq!(parse_time("0:05"), Ok(5.0));
    }

    #[test]
    fn time_rejects_bad_forms() {
        for s in ["", "22:", ":30", "22:60", "1:2:3:4", "a:00", "-1", "22:-1", "1.5:00"] {
            assert!(parse_time(s).is_err(), "{s}");
        }
    }

    #[test]
    fn args_take_clock_style_times() {
        let c = Cli::try_parse_from(["soramimi-rs", "a.webm", "--start", "22:00", "--end", "22:30"]).unwrap();
        assert_eq!((c.start, c.end), (Some(1320.0), Some(1350.0)));
    }

    #[test]
    fn args_parse_like_the_python_tool() {
        let c = Cli::try_parse_from([
            "soramimi-rs", "a.mp3", "--start", "12", "--end", "20.5", "--model", "base",
            "--candidates", "3", "--json",
        ])
        .unwrap();
        assert_eq!(c.audio, "a.mp3");
        assert_eq!((c.start, c.end), (Some(12.0), Some(20.5)));
        assert_eq!(c.model, ModelSize::Base);
        assert_eq!(c.candidates, 3);
        assert!(c.json);
    }

    #[test]
    fn defaults_are_tiny_one_candidate_text() {
        let c = Cli::try_parse_from(["soramimi-rs", "a.mp3"]).unwrap();
        assert_eq!(c.model, ModelSize::Tiny);
        assert_eq!(c.candidates, 1);
        assert!(!c.json && c.start.is_none() && c.end.is_none());
    }

    #[test]
    fn unknown_model_is_rejected() {
        assert!(Cli::try_parse_from(["soramimi-rs", "a.mp3", "--model", "huge"]).is_err());
        assert!(Cli::try_parse_from(["soramimi-rs"]).is_err());
    }

    #[test]
    fn url_argument_is_refused_before_anything_runs() {
        for url in ["http://example.com/a.mp3", "https://example.com/a.webm"] {
            let c = Cli::try_parse_from(["soramimi-rs", url]).unwrap();
            let err = go(&c).unwrap_err().to_string();
            assert!(err.contains("URL"), "{err}");
        }
    }
}

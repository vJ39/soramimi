//! 文字列まわりの純粋な関数(ひらがな→カタカナ、掃除、繰り返しの縮め、時刻の表示)。

/// ひらがなをカタカナにする(それ以外はそのまま)。
pub fn to_katakana(s: &str) -> String {
    s.chars()
        .map(|c| {
            if ('ぁ'..='ゖ').contains(&c) {
                char::from_u32(c as u32 + 0x60).unwrap_or(c)
            } else {
                c
            }
        })
        .collect()
}

/// 記号・空白を取り除く(文字・数字・長音だけ残す)。
pub fn clean_text(s: &str) -> String {
    s.chars().filter(|c| *c == 'ー' || c.is_alphanumeric()).collect()
}

/// 同じ並びの暴走(認識器の繰り返し)を `max_repeat` 回までに縮める。
/// 各位置で短い並びから試す(Python 版の `(.{1,24}?)\1{N,}` と同じ)。
pub fn collapse_repeats(s: &str, max_repeat: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    'outer: while i < chars.len() {
        for len in 1..=24usize {
            if i + len > chars.len() {
                break;
            }
            let unit = &chars[i..i + len];
            let mut count = 1;
            while i + (count + 1) * len <= chars.len()
                && chars[i + count * len..i + (count + 1) * len] == *unit
            {
                count += 1;
            }
            if count > max_repeat {
                for _ in 0..max_repeat {
                    out.extend(unit);
                }
                i += count * len;
                continue 'outer;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// 読みの断片をカタカナにして、記号を掃除し、空白でつなぐ。
pub fn normalize_reading(parts: &[String]) -> String {
    let cleaned: Vec<String> = parts
        .iter()
        .map(|p| clean_text(&to_katakana(p)))
        .filter(|p| !p.is_empty())
        .collect();
    collapse_repeats(&cleaned.join(" "), 2)
}

/// `mm:ss.s`(分は 2 桁以上)。
pub fn format_time(sec: f64) -> String {
    let tenths = (sec * 10.0).round() as i64;
    let (m, rest) = (tenths / 600, tenths % 600);
    format!("{:02}:{:04.1}", m, rest as f64 / 10.0)
}

/// `http://` のような方式つきの文字列、または `www.` で始まるものは URL とみなす。
pub fn looks_like_url(arg: &str) -> bool {
    let lower = arg.to_lowercase();
    if lower.starts_with("www.") {
        return true;
    }
    match lower.find("://") {
        Some(pos) if pos > 0 => {
            let scheme = &lower[..pos];
            let mut cs = scheme.chars();
            cs.next().map_or(false, |c| c.is_ascii_alphabetic())
                && cs.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '.' | '-'))
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hiragana_becomes_katakana() {
        assert_eq!(to_katakana("かたかな"), "カタカナ");
        assert_eq!(to_katakana("ひらがなABC漢字ー"), "ヒラガナABC漢字ー");
    }

    #[test]
    fn clean_text_drops_symbols_and_spaces_but_keeps_long_mark() {
        assert_eq!(clean_text(" 空耳、って！ (笑) "), "空耳って笑");
        assert_eq!(clean_text("ラーメン!?"), "ラーメン");
    }

    #[test]
    fn normalize_joins_with_space_and_skips_empty() {
        let parts: Vec<String> = ["ソラ", "ミミー", "、"].iter().map(|s| s.to_string()).collect();
        assert_eq!(normalize_reading(&parts), "ソラ ミミー");
        assert_eq!(normalize_reading(&["そら".to_string()]), "ソラ");
    }

    #[test]
    fn repeats_are_collapsed_to_two() {
        assert_eq!(collapse_repeats(&"アイ".repeat(40), 2), "アイアイ");
        assert_eq!(collapse_repeats(&"ア".repeat(10), 2), "アア");
        assert_eq!(collapse_repeats("ソラミミ", 2), "ソラミミ");
        assert_eq!(collapse_repeats("アアイウ", 2), "アアイウ");
        assert_eq!(collapse_repeats("エアアアオ", 2), "エアアオ");
        assert_eq!(collapse_repeats("", 2), "");
    }

    #[test]
    fn time_format_is_mm_ss_tenths() {
        assert_eq!(format_time(12.34), "00:12.3");
        assert_eq!(format_time(75.0), "01:15.0");
        assert_eq!(format_time(3725.5), "62:05.5");
        assert_eq!(format_time(0.0), "00:00.0");
    }

    #[test]
    fn url_detection() {
        assert!(looks_like_url("http://a/b.mp3"));
        assert!(looks_like_url("https://a"));
        assert!(looks_like_url("HTTPS://a"));
        assert!(looks_like_url("s3://bucket/a.wav"));
        assert!(looks_like_url("www.example.com/a.mp3"));
        assert!(!looks_like_url("/home/me/a.mp3"));
        assert!(!looks_like_url("./a.mp3"));
        assert!(!looks_like_url("C:\\music\\a.mp3"));
        assert!(!looks_like_url("my song.mp3"));
    }
}

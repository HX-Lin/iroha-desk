from __future__ import annotations

import re

DIGRAPH_MAP: dict[str, str] = {
    "イェ": "je",
    "ウィ": "wi",
    "ウェ": "we",
    "ウォ": "wo",
    "キャ": "kja",
    "キュ": "kjɯ",
    "キョ": "kjo",
    "ギャ": "ɡja",
    "ギュ": "ɡjɯ",
    "ギョ": "ɡjo",
    "シャ": "ɕa",
    "シュ": "ɕɯ",
    "シェ": "ɕe",
    "ショ": "ɕo",
    "ジャ": "ʥa",
    "ジュ": "ʥɯ",
    "ジェ": "ʥe",
    "ジョ": "ʥo",
    "チャ": "ʨa",
    "チュ": "ʨɯ",
    "チェ": "ʨe",
    "チョ": "ʨo",
    "ヂャ": "ʥa",
    "ヂュ": "ʥɯ",
    "ヂョ": "ʥo",
    "ツァ": "ʦa",
    "ツィ": "ʦi",
    "ツェ": "ʦe",
    "ツォ": "ʦo",
    "ティ": "ti",
    "テュ": "tjɯ",
    "ディ": "di",
    "デュ": "djɯ",
    "トゥ": "tɯ",
    "ドゥ": "dɯ",
    "ニャ": "ɲa",
    "ニュ": "ɲɯ",
    "ニェ": "ɲe",
    "ニョ": "ɲo",
    "ヒャ": "ça",
    "ヒュ": "çɯ",
    "ヒェ": "çe",
    "ヒョ": "ço",
    "ビャ": "bja",
    "ビュ": "bjɯ",
    "ビョ": "bjo",
    "ピャ": "pja",
    "ピュ": "pjɯ",
    "ピョ": "pjo",
    "ファ": "ɸa",
    "フィ": "ɸi",
    "フェ": "ɸe",
    "フォ": "ɸo",
    "ミャ": "mja",
    "ミュ": "mjɯ",
    "ミョ": "mjo",
    "リャ": "ɾja",
    "リュ": "ɾjɯ",
    "リョ": "ɾjo",
    "ヴァ": "va",
    "ヴィ": "vi",
    "ヴェ": "ve",
    "ヴォ": "vo",
}

MONOGRAPH_MAP: dict[str, str] = {
    "ァ": "a", "ア": "a",
    "ィ": "i", "イ": "i",
    "ゥ": "ɯ", "ウ": "ɯ",
    "ェ": "e", "エ": "e",
    "ォ": "o", "オ": "o",
    "カ": "ka", "ガ": "ɡa",
    "キ": "ki", "ギ": "ɡi",
    "ク": "kɯ", "グ": "ɡɯ",
    "ケ": "ke", "ゲ": "ɡe",
    "コ": "ko", "ゴ": "ɡo",
    "サ": "sa", "ザ": "za",
    "シ": "ɕi", "ジ": "ʥi",
    "ス": "sɯ", "ズ": "zɯ",
    "セ": "se", "ゼ": "ze",
    "ソ": "so", "ゾ": "zo",
    "タ": "ta", "ダ": "da",
    "チ": "ʨi", "ヂ": "ʥi",
    "ッ": "ʔ",
    "ツ": "ʦɯ", "ヅ": "zɯ",
    "テ": "te", "デ": "de",
    "ト": "to", "ド": "do",
    "ナ": "na", "ニ": "ni", "ヌ": "nɯ", "ネ": "ne", "ノ": "no",
    "ハ": "ha", "バ": "ba", "パ": "pa",
    "ヒ": "çi", "ビ": "bi", "ピ": "pi",
    "フ": "ɸɯ", "ブ": "bɯ", "プ": "pɯ",
    "ヘ": "he", "ベ": "be", "ペ": "pe",
    "ホ": "ho", "ボ": "bo", "ポ": "po",
    "マ": "ma", "ミ": "mi", "ム": "mɯ", "メ": "me", "モ": "mo",
    "ャ": "ja", "ヤ": "ja",
    "ュ": "jɯ", "ユ": "jɯ",
    "ョ": "jo", "ヨ": "jo",
    "ラ": "ɾa", "リ": "ɾi", "ル": "ɾɯ", "レ": "ɾe", "ロ": "ɾo",
    "ヮ": "wa", "ワ": "wa", "ヰ": "i", "ヱ": "e", "ヲ": "o",
    "ン": "ɴ", "ヴ": "vɯ", "ー": "ː",
}

PUNCT_MAP: dict[str, str] = {
    "。": ". ",
    "、": ", ",
    "，": ", ",
    "！": "! ",
    "？": "? ",
    "…": "... ",
    "・": " ",
    "「": "",
    "」": "",
    "『": "",
    "』": "",
    "（": " ",
    "）": " ",
}


def japanese_to_kokoro_phonemes(text: str) -> str:
    """Convert Japanese text into IPA phonemes compatible with Kokoro DEFAULT_VOCAB."""
    import pyopenjtalk

    kana = pyopenjtalk.g2p(text, kana=True)
    out: list[str] = []
    i = 0
    n = len(kana)
    while i < n:
        if i + 1 < n and kana[i : i + 2] in DIGRAPH_MAP:
            out.append(DIGRAPH_MAP[kana[i : i + 2]])
            i += 2
            continue
        ch = kana[i]
        if ch in MONOGRAPH_MAP:
            out.append(MONOGRAPH_MAP[ch])
        elif ch in PUNCT_MAP:
            out.append(PUNCT_MAP[ch])
        elif ch in ".!?,;: ":
            out.append(ch)
        i += 1
    return re.sub(r"\s+", " ", "".join(out)).strip()

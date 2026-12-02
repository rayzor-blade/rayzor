//! The structure `haxe.xml.Parser` builds, found without running its Haxe source.
//!
//! Only input that parser accepts in non-strict mode is handled. Anything it
//! would reject, and the numeric character references the parser encodes per
//! target, yield `None`, so the caller runs the Haxe parser and gets its
//! exception.

/// A node of the parsed document, children in order.
#[derive(Debug, PartialEq)]
pub(super) enum XmlNode {
    Element {
        name: String,
        attributes: Vec<(String, String)>,
        children: Vec<XmlNode>,
    },
    PCData(String),
    CData(String),
    Comment(String),
    DocType(String),
    Instruction(String),
}

#[derive(Clone, Copy, PartialEq)]
enum State {
    IgnoreSpaces,
    Begin,
    BeginNode,
    TagName,
    Body,
    AttribName,
    Equals,
    AttvalBegin,
    AttribVal,
    Childs,
    Close,
    WaitEnd,
    WaitEndRet,
    PCData,
    Header,
    Comment,
    DocType,
    CData,
    Escape,
}

/// The children of the document `text` holds.
pub(super) fn parse_document(text: &str) -> Option<Vec<XmlNode>> {
    let chars: Vec<char> = text.chars().collect();
    let mut children = Vec::new();
    parse(&chars, 0, None, &mut children)?;
    Some(children)
}

fn is_valid_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, ':' | '.' | '_' | '-')
}

fn text_of(chars: &[char], start: usize, length: usize) -> String {
    chars.iter().skip(start).take(length).collect()
}

/// Reads the content of one element, or of the document when `parent` is
/// none, from `p`; the position it stops at.
fn parse(
    chars: &[char],
    mut p: usize,
    parent: Option<&str>,
    out: &mut Vec<XmlNode>,
) -> Option<usize> {
    let at = |index: usize| chars.get(index).copied();
    let mut state = State::Begin;
    let mut next = State::Begin;
    let mut escape_next = State::Begin;
    let mut name = String::new();
    let mut start = 0usize;
    let mut subs = 0usize;
    let mut brackets = 0i64;
    let mut buf = String::new();
    let mut quote = None;
    while p < chars.len() {
        let c = chars[p];
        match state {
            State::IgnoreSpaces => {
                if !matches!(c, '\n' | '\r' | '\t' | ' ') {
                    state = next;
                    continue;
                }
            }
            State::Begin => {
                if c == '<' {
                    state = State::IgnoreSpaces;
                    next = State::BeginNode;
                } else {
                    start = p;
                    state = State::PCData;
                    continue;
                }
            }
            State::PCData => {
                if c == '<' {
                    buf.push_str(&text_of(chars, start, p - start));
                    out.push(XmlNode::PCData(std::mem::take(&mut buf)));
                    subs += 1;
                    state = State::IgnoreSpaces;
                    next = State::BeginNode;
                } else if c == '&' {
                    buf.push_str(&text_of(chars, start, p - start));
                    state = State::Escape;
                    escape_next = State::PCData;
                    start = p + 1;
                }
            }
            State::CData => {
                if c == ']' && at(p + 1) == Some(']') && at(p + 2) == Some('>') {
                    out.push(XmlNode::CData(text_of(chars, start, p - start)));
                    subs += 1;
                    p += 2;
                    state = State::Begin;
                }
            }
            State::BeginNode => match c {
                '!' => {
                    if at(p + 1) == Some('[') {
                        p += 2;
                        if !text_of(chars, p, 6).eq_ignore_ascii_case("CDATA[") {
                            return None;
                        }
                        p += 5;
                        state = State::CData;
                        start = p + 1;
                    } else if matches!(at(p + 1), Some('D' | 'd')) {
                        if !text_of(chars, p + 2, 6).eq_ignore_ascii_case("OCTYPE") {
                            return None;
                        }
                        p += 8;
                        state = State::DocType;
                        start = p + 1;
                    } else if at(p + 1) != Some('-') || at(p + 2) != Some('-') {
                        return None;
                    } else {
                        p += 2;
                        state = State::Comment;
                        start = p + 1;
                    }
                }
                '?' => {
                    state = State::Header;
                    start = p;
                }
                '/' => {
                    parent?;
                    start = p + 1;
                    state = State::IgnoreSpaces;
                    next = State::Close;
                }
                _ => {
                    state = State::TagName;
                    start = p;
                    continue;
                }
            },
            State::TagName => {
                if !is_valid_char(c) {
                    if p == start {
                        return None;
                    }
                    out.push(XmlNode::Element {
                        name: text_of(chars, start, p - start),
                        attributes: Vec::new(),
                        children: Vec::new(),
                    });
                    subs += 1;
                    state = State::IgnoreSpaces;
                    next = State::Body;
                    continue;
                }
            }
            State::Body => match c {
                '/' => state = State::WaitEnd,
                '>' => state = State::Childs,
                _ => {
                    state = State::AttribName;
                    start = p;
                    continue;
                }
            },
            State::AttribName => {
                if !is_valid_char(c) {
                    if start == p {
                        return None;
                    }
                    name = text_of(chars, start, p - start);
                    let Some(XmlNode::Element { attributes, .. }) = out.last() else {
                        return None;
                    };
                    if attributes.iter().any(|(held, _)| *held == name) {
                        return None;
                    }
                    state = State::IgnoreSpaces;
                    next = State::Equals;
                    continue;
                }
            }
            State::Equals => {
                if c != '=' {
                    return None;
                }
                state = State::IgnoreSpaces;
                next = State::AttvalBegin;
            }
            State::AttvalBegin => {
                if c != '"' && c != '\'' {
                    return None;
                }
                buf.clear();
                state = State::AttribVal;
                start = p + 1;
                quote = Some(c);
            }
            State::AttribVal => {
                if c == '&' {
                    buf.push_str(&text_of(chars, start, p - start));
                    state = State::Escape;
                    escape_next = State::AttribVal;
                    start = p + 1;
                } else if Some(c) == quote {
                    buf.push_str(&text_of(chars, start, p - start));
                    let Some(XmlNode::Element { attributes, .. }) = out.last_mut() else {
                        return None;
                    };
                    attributes.push((std::mem::take(&mut name), std::mem::take(&mut buf)));
                    state = State::IgnoreSpaces;
                    next = State::Body;
                }
            }
            State::Childs => {
                let Some(XmlNode::Element {
                    name: element,
                    children,
                    ..
                }) = out.last_mut()
                else {
                    return None;
                };
                let element = element.clone();
                p = parse(chars, p, Some(&element), children)?;
                start = p;
                state = State::Begin;
            }
            State::WaitEnd => {
                if c != '>' {
                    return None;
                }
                state = State::Begin;
            }
            State::WaitEndRet => {
                if c != '>' {
                    return None;
                }
                if subs == 0 {
                    out.push(XmlNode::PCData(String::new()));
                }
                return Some(p);
            }
            State::Close => {
                if !is_valid_char(c) {
                    if start == p {
                        return None;
                    }
                    if parent != Some(text_of(chars, start, p - start).as_str()) {
                        return None;
                    }
                    state = State::IgnoreSpaces;
                    next = State::WaitEndRet;
                    continue;
                }
            }
            State::Comment => {
                if c == '-' && at(p + 1) == Some('-') && at(p + 2) == Some('>') {
                    out.push(XmlNode::Comment(text_of(chars, start, p - start)));
                    subs += 1;
                    p += 2;
                    state = State::Begin;
                }
            }
            State::DocType => {
                if c == '[' {
                    brackets += 1;
                } else if c == ']' {
                    brackets -= 1;
                } else if c == '>' && brackets == 0 {
                    out.push(XmlNode::DocType(text_of(chars, start, p - start)));
                    subs += 1;
                    state = State::Begin;
                }
            }
            State::Header => {
                if c == '?' && at(p + 1) == Some('>') {
                    p += 1;
                    out.push(XmlNode::Instruction(text_of(
                        chars,
                        start + 1,
                        (p - start).saturating_sub(2),
                    )));
                    subs += 1;
                    state = State::Begin;
                }
            }
            State::Escape => {
                if c == ';' {
                    let entity = text_of(chars, start, p - start).to_lowercase();
                    if entity.starts_with('#') {
                        return None;
                    }
                    match entity.as_str() {
                        "lt" => buf.push('<'),
                        "gt" => buf.push('>'),
                        "amp" => buf.push('&'),
                        "quot" => buf.push('"'),
                        "apos" => buf.push('\''),
                        other => {
                            buf.push('&');
                            buf.push_str(other);
                            buf.push(';');
                        }
                    }
                    start = p + 1;
                    state = escape_next;
                } else if !is_valid_char(c) && c != '#' {
                    buf.push('&');
                    buf.push_str(&text_of(chars, start, p - start));
                    // The character is read again in the state the escape returns to.
                    p -= 1;
                    start = p + 1;
                    state = escape_next;
                }
            }
        }
        p += 1;
    }
    if state == State::Begin {
        start = p;
        state = State::PCData;
    }
    if state == State::PCData {
        if parent.is_some() {
            return None;
        }
        if p != start {
            buf.push_str(&text_of(chars, start, p - start));
        }
        if !buf.is_empty() || subs == 0 {
            out.push(XmlNode::PCData(buf));
        }
        return Some(p);
    }
    if state == State::Escape && escape_next == State::PCData {
        buf.push('&');
        buf.push_str(&text_of(chars, start, p - start));
        out.push(XmlNode::PCData(buf));
        return Some(p);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn element(name: &str, attributes: &[(&str, &str)], children: Vec<XmlNode>) -> XmlNode {
        XmlNode::Element {
            name: name.into(),
            attributes: attributes
                .iter()
                .map(|(key, value)| (key.to_string(), value.to_string()))
                .collect(),
            children,
        }
    }

    #[test]
    fn an_element_keeps_its_attributes_and_children_in_order() {
        let parsed = parse_document(
            r#"<svg width="24" height='24'><path d="M0 0h1" fill="none"/><g> <rect/></g></svg>"#,
        );
        assert_eq!(
            parsed,
            Some(vec![element(
                "svg",
                &[("width", "24"), ("height", "24")],
                vec![
                    element("path", &[("d", "M0 0h1"), ("fill", "none")], vec![]),
                    element(
                        "g",
                        &[],
                        vec![XmlNode::PCData(" ".into()), element("rect", &[], vec![])]
                    ),
                ]
            )])
        );
    }

    #[test]
    fn text_comments_and_markup_declarations_become_their_own_nodes() {
        assert_eq!(
            parse_document(
                r#"<?xml version="1.0"?><!DOCTYPE a [<!ENTITY b "c">]><!-- hi --><a>x<![CDATA[<y>]]>z</a>"#
            ),
            Some(vec![
                XmlNode::Instruction("xml version=\"1.0\"".into()),
                XmlNode::DocType("a [<!ENTITY b \"c\">]".into()),
                XmlNode::Comment(" hi ".into()),
                element(
                    "a",
                    &[],
                    vec![
                        XmlNode::PCData("x".into()),
                        XmlNode::CData("<y>".into()),
                        XmlNode::PCData("z".into()),
                    ]
                ),
            ])
        );
        assert_eq!(
            parse_document(""),
            Some(vec![XmlNode::PCData(String::new())])
        );
        assert_eq!(
            parse_document("plain"),
            Some(vec![XmlNode::PCData("plain".into())])
        );
        assert_eq!(
            parse_document("<a></a>"),
            Some(vec![element(
                "a",
                &[],
                vec![XmlNode::PCData(String::new())]
            )])
        );
    }

    #[test]
    fn named_entities_unescape_and_unknown_ones_stay_as_written() {
        assert_eq!(
            parse_document(r#"<a b="&lt;&amp;&quot;&apos;&gt;">&lt;&foo;&</a>"#),
            Some(vec![element(
                "a",
                &[("b", "<&\"'>")],
                vec![XmlNode::PCData("<&foo;&".into())]
            )])
        );
        // The text ends inside an escape: the ampersand is kept.
        assert_eq!(
            parse_document("a &lt"),
            Some(vec![XmlNode::PCData("a &lt".into())])
        );
    }

    #[test]
    fn input_the_haxe_parser_rejects_is_left_to_it() {
        for text in [
            "<a>",
            "<a></b>",
            "</a>",
            "<a b=c/>",
            "<a b='1' b='2'/>",
            "<a b",
            "<a =1/>",
            "<!x>",
            "<![CDAT[x]]>",
            "<a>&#65;</a>",
            "<a/ >",
        ] {
            assert_eq!(parse_document(text), None, "{text}");
        }
    }
}

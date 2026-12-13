// ! Haxe Conditional Compilation Preprocessor
//!
//! This module handles Haxe's conditional compilation directives (#if, #else, #elseif, #end)
//! by preprocessing the source code before parsing.
//!
//! Haxe supports conditional compilation based on compiler defines like:
//! - Platform targets: js, jvm, cpp, cs, python, lua, etc.
//! - Features: debug, release, etc.
//! - Custom defines
//!
//! Since Rayzor is a new target, we need to:
//! 1. Define which platform defines are active (rayzor, and maybe sys for system access)
//! 2. Strip out platform-specific code for other targets
//! 3. Keep only code that applies to Rayzor

use std::collections::{BTreeMap, HashSet};

/// Configuration for conditional compilation
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PreprocessorConfig {
    /// Active compiler defines (e.g., "rayzor", "sys", "debug")
    pub defines: HashSet<String>,
    /// Values for explicit -D settings; presence-only defines default to "1".
    pub values: BTreeMap<String, String>,
}

impl Default for PreprocessorConfig {
    fn default() -> Self {
        let mut defines = HashSet::new();

        // Rayzor is our target
        defines.insert("rayzor".to_string());

        // We support system access
        defines.insert("sys".to_string());
        defines.insert("target.sys".to_string());
        defines.insert("target.threaded".to_string());

        // Strings hold Unicode (UTF-8 bytes, code points through addChar and
        // fromCharCode), so the stdlib takes its unicode branches; not utf16.
        defines.insert("target.unicode".to_string());

        // Statically typed native target: basic types are not nullable, an
        // Int slot reads 0 where a dynamic target reads null.
        defines.insert("static".to_string());
        defines.insert("target.static".to_string());

        // Add debug in debug builds
        #[cfg(debug_assertions)]
        defines.insert("debug".to_string());

        Self {
            defines,
            values: BTreeMap::new(),
        }
    }
}

impl PreprocessorConfig {
    /// Haxe exposes both spellings of a hyphenated command-line define.
    pub fn define(&mut self, setting: &str) {
        let (name, value) = setting.split_once('=').unwrap_or((setting, "1"));
        for name in [name.to_string(), name.replace('-', "_")] {
            self.defines.insert(name.clone());
            self.values.insert(name, value.to_string());
        }
    }

    pub fn add_defines<'a>(&mut self, defines: impl IntoIterator<Item = &'a String>) {
        for define in defines {
            self.define(define);
        }
    }
}

/// Preprocess Haxe source code to handle conditional compilation
///
/// This strips out platform-specific code that doesn't apply to Rayzor.
///
/// # Example
/// ```ignore
/// let source = r#"
/// #if jvm
/// @:runtimeValue
/// #end
/// @:coreType abstract Void {}
/// "#;
///
/// let config = PreprocessorConfig::default();
/// let preprocessed = preprocess(source, &config);
/// // Result: "@:coreType abstract Void {}"
/// // (jvm-specific metadata removed)
/// ```
/// The condition text of a `#if` / `#elseif`, with any trailing comment removed.
///
/// The rest of the directive line is NOT all condition: the stdlib and the
/// Haxe test corpus both write `#if !hl // too many arguments in HL`, and
/// feeding the comment to the evaluator makes the whole condition false --
/// silently compiling the wrong branch. A `//` inside a quoted string (a
/// define compared against a string literal) is not a comment.
fn condition_text(rest: &str) -> &str {
    let bytes = rest.as_bytes();
    let mut in_string = false;
    let mut quote = b'"';
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if in_string {
            if c == b'\\' {
                i += 2;
                continue;
            }
            if c == quote {
                in_string = false;
            }
        } else if c == b'"' || c == b'\'' {
            in_string = true;
            quote = c;
        } else if c == b'/' && i + 1 < bytes.len() && (bytes[i + 1] == b'/' || bytes[i + 1] == b'*')
        {
            return rest[..i].trim_end();
        }
        i += 1;
    }
    rest.trim_end()
}

pub fn preprocess(source: &str, config: &PreprocessorConfig) -> String {
    // A tab after `#if` or `#elseif` separates the condition like a space.
    let tabs_replaced;
    let source = if source.contains("#if\t") || source.contains("#elseif\t") {
        tabs_replaced = source
            .replace("#if\t", "#if ")
            .replace("#elseif\t", "#elseif ");
        tabs_replaced.as_str()
    } else {
        source
    };
    let mut result = String::with_capacity(source.len());
    let lines: Vec<&str> = source.lines().collect();
    let mut i = 0;

    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim_start();

        // An inline `#if` inside an expression whose `#end` is on a later line
        // (`var l = #if neko v.length #else __getField(v,\n "length") #end;`):
        // the lines up to the balancing `#end` are one inline conditional.
        let depth_of =
            |l: &str| l.matches("#if ").count() as i32 - l.matches("#end").count() as i32;
        // The same holds for a line that opens with `#if` and carries its own
        // `#else`: `#if !x; #else {` ... `} #end`.
        if (!trimmed.starts_with("#if ") || trimmed.contains("#else"))
            && line.contains("#if ")
            && depth_of(line) > 0
        {
            let mut depth = depth_of(line);
            let mut j = i;
            let mut joined = line.to_string();
            while depth > 0 && j + 1 < lines.len() {
                j += 1;
                joined.push('\n');
                joined.push_str(lines[j]);
                depth += depth_of(lines[j]);
            }
            if depth == 0 {
                let processed = process_inline_conditionals(&joined, config);
                let emitted = processed.lines().count().max(1);
                result.push_str(&processed);
                result.push('\n');
                // Blank lines keep every later line at its source number.
                for _ in emitted..(j - i + 1) {
                    result.push('\n');
                }
                i = j + 1;
                continue;
            }
        }

        // Check if this line contains inline conditionals (e.g., return #if flash ... #else ... #end;)
        if line.contains("#if ") && line.contains("#end") {
            // Process inline conditional
            let processed = process_inline_conditionals(line, config);
            result.push_str(&processed);
            result.push('\n');
            i += 1;
        } else if trimmed.starts_with("#if ") {
            // Parse conditional block
            let condition = condition_text(trimmed.strip_prefix("#if ").unwrap().trim());
            let (block_lines, end_idx) = extract_conditional_block(&lines, i);

            // Process the conditional block and extract the appropriate branch
            let selected_lines = process_conditional_block(&block_lines, condition, config);

            // Recursively preprocess the selected branch so nested
            // `#if/#end` blocks inside the chosen branch are also resolved.
            // Without this a nested `#if flash` inside an active `#if !eval`
            // would leak through as raw tokens and break downstream parsing.
            let joined: String = selected_lines.join("\n");
            let nested = preprocess(&joined, config);
            // A blank line stands in for the `#if` and for every line not
            // taken, so each line keeps its source number for diagnostics and
            // editor positions.
            result.push('\n');
            result.push_str(&nested);
            if !selected_lines.is_empty() {
                result.push('\n');
            }
            let emitted = 1 + selected_lines.len();
            let consumed = end_idx.saturating_sub(i) + 1;
            for _ in emitted..consumed {
                result.push('\n');
            }

            i = end_idx + 1;
        } else if trimmed.starts_with("#else")
            || trimmed.starts_with("#elseif ")
            || trimmed.starts_with("#end")
        {
            // These should be handled by extract_conditional_block
            // If we encounter them here, just skip them -- as a blank line, so
            // the lines after keep their numbers.
            result.push('\n');
            i += 1;
        } else if trimmed.starts_with("#error") {
            // Skip #error directives - they're compile-time messages
            result.push('\n');
            i += 1;
        } else {
            // Regular line, keep it
            result.push_str(line);
            result.push('\n');
            i += 1;
        }
    }

    // Preserve original trailing newline behavior: if source didn't end
    // with newline, don't add one; if it did, keep it.
    if !source.ends_with('\n') && result.ends_with('\n') {
        result.pop();
    }

    result
}

/// Process inline conditional compilation expressions
///
/// Handles patterns like: `return #if flash __global__["isFinite"](i); #else false; #end`
///
/// This extracts the condition, if-branch, and else-branch, evaluates the condition,
/// and returns the appropriate branch.
fn process_inline_conditionals(line: &str, config: &PreprocessorConfig) -> String {
    let mut result = String::new();
    let mut pos = 0;
    let bytes = line.as_bytes();

    while pos < bytes.len() {
        // Look for #if
        if let Some(if_start) = line[pos..].find("#if ") {
            let absolute_if_start = pos + if_start;

            // Add everything before #if
            result.push_str(&line[pos..absolute_if_start]);

            // Find the condition (from "#if " until we find whitespace)
            let cond_start = absolute_if_start + 4; // Skip "#if "

            // Condition can include: identifiers, !, ||, &&, ()
            // Find where the condition ends (first whitespace that ends the condition)
            // Where the condition ends. Whitespace only ends it OUTSIDE
            // parentheses and only when neither side of the space is an
            // operator: `#if (!js || analyzer) inline #end` used to stop at the
            // space AFTER `||`, leaving the condition as `(!js ||` and
            // `analyzer)` as content, because the scan looked only forward for
            // an operator and never tracked parens.
            let mut cond_end = cond_start;
            let mut depth = 0i32;
            for (i, ch) in line[cond_start..].char_indices() {
                match ch {
                    '(' => depth += 1,
                    ')' => depth -= 1,
                    // A `;` is the body's, as in `#if !x; #else {`.
                    ';' if depth <= 0 => {
                        cond_end = cond_start + i;
                        break;
                    }
                    c if c.is_whitespace() && depth <= 0 => {
                        let before = line[cond_start..cond_start + i].trim_end();
                        let after = line[cond_start + i..].trim_start();
                        let joins =
                            |t: &str| t.ends_with("||") || t.ends_with("&&") || t.ends_with('!');
                        let opens = |t: &str| {
                            t.starts_with("||") || t.starts_with("&&") || t.starts_with('!')
                        };
                        if !joins(before) && !opens(after) {
                            cond_end = cond_start + i;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if cond_end == cond_start {
                cond_end = line.len();
            }

            // The chain up to #end: the `#if` arm, any `#elseif` arms, an
            // optional `#else` arm. `#elseif` is looked for before `#else`,
            // which is its prefix.
            let end_pos = line[cond_end..].find("#end").map(|idx| cond_end + idx);

            if let Some(end_idx) = end_pos {
                let condition = line[cond_start..cond_end].trim();
                let body = &line[cond_end..end_idx];
                // (condition or None for `#else`, content)
                let mut arms: Vec<(Option<String>, &str)> = Vec::new();
                let mut arm_cond: Option<String> = Some(condition.to_string());
                let mut arm_start = 0;
                let mut scan = 0;
                while scan < body.len() {
                    let rest = &body[scan..];
                    if let Some(rel) = rest.find("#else") {
                        let at = scan + rel;
                        arms.push((arm_cond.take(), &body[arm_start..at]));
                        if body[at..].starts_with("#elseif") {
                            let cstart = at + "#elseif".len();
                            let ctext = &body[cstart..];
                            let clen = ctext
                                .trim_start()
                                .find(char::is_whitespace)
                                .map(|i| ctext.len() - ctext.trim_start().len() + i)
                                .unwrap_or(ctext.len());
                            arm_cond = Some(ctext[..clen].trim().to_string());
                            arm_start = cstart + clen;
                        } else {
                            arm_cond = None;
                            arm_start = at + "#else".len();
                        }
                        scan = arm_start;
                    } else {
                        break;
                    }
                }
                arms.push((arm_cond, &body[arm_start..]));

                let taken = arms.iter().find(|(c, _)| match c {
                    Some(c) => evaluate_condition(c, config),
                    None => true,
                });
                if let Some((_, branch)) = taken {
                    let branch = branch.trim();
                    let has_semicolon = branch.ends_with(';');
                    let content = branch.trim_matches(|c: char| c == ';' || c.is_whitespace());
                    result.push_str(content);
                    if has_semicolon {
                        result.push(';');
                    }
                }

                pos = end_idx + 4; // Skip "#end"
            } else {
                // No matching #end, just add the rest of the line
                result.push_str(&line[pos..]);
                break;
            }
        } else {
            // No more #if directives
            result.push_str(&line[pos..]);
            break;
        }
    }

    result
}

/// The lines between a block's `#if` and `#end`, one entry per source line:
/// the taken branch's own lines, and an empty line for every directive and
/// every line of a branch not taken, so each kept line stays at its number.
fn process_conditional_block<'a>(
    block_lines: &[&'a str],
    initial_condition: &str,
    config: &PreprocessorConfig,
) -> Vec<&'a str> {
    let mut result = Vec::new();
    let mut i = 1; // Skip the #if line
    let mut condition_met = evaluate_condition(initial_condition, config);
    let mut in_active_branch = condition_met;
    let mut depth = 0; // Track nested #if blocks

    while i + 1 < block_lines.len() {
        // Skip the #end line
        let line = block_lines[i];
        let trimmed = line.trim_start();
        i += 1;

        // A nested block passes through whole, to be resolved recursively.
        if trimmed.starts_with("#if ") {
            depth += 1;
            result.push(if in_active_branch { line } else { "" });
            continue;
        }
        if depth > 0 {
            if trimmed.starts_with("#end") {
                depth -= 1;
            }
            result.push(if in_active_branch { line } else { "" });
            continue;
        }

        // At depth 0, handle our block's directives
        if trimmed.starts_with("#elseif ") {
            in_active_branch = false;
            if !condition_met {
                let cond = condition_text(trimmed.strip_prefix("#elseif ").unwrap().trim());
                if evaluate_condition(cond, config) {
                    condition_met = true;
                    in_active_branch = true;
                }
            }
            result.push("");
            continue;
        }

        if trimmed.starts_with("#else") {
            in_active_branch = !condition_met;
            result.push("");
            continue;
        }

        let keep = in_active_branch && !trimmed.starts_with("#error");
        result.push(if keep { line } else { "" });
    }

    result
}

/// Extract a conditional block from #if to #end
/// Returns (lines in block, ending line index)
fn extract_conditional_block<'a>(lines: &[&'a str], start_idx: usize) -> (Vec<&'a str>, usize) {
    let mut block = vec![lines[start_idx]];
    let mut depth = 1;
    let mut i = start_idx + 1;

    while i < lines.len() && depth > 0 {
        let line = lines[i];
        let trimmed = line.trim_start();

        // Inline `#if ... #end` on a single line balances out; count
        // BOTH directives by occurrence so a body line like
        // `#if lua return foo; #else return bar; #end` contributes net 0
        // to the nesting depth (one for #if, one for #end). Without
        // this an inline pair stuck depth at 2 and the outer block's
        // matching `#end` never zeroed it, so the recursive
        // preprocessor consumed the rest of the file.
        if trimmed.starts_with("#if ") {
            // Block-form #if at the line head. Count this one normally
            // and ALSO any inline #if/#end pairs after it.
            depth += 1;
            depth +=
                count_inline_directives(trimmed.strip_prefix("#if ").unwrap_or(trimmed), "#if ");
            depth -= count_inline_directives(line, "#end");
        } else if trimmed.starts_with("#end") {
            depth -= 1;
        } else {
            // Plain content line — may still contain inline #if/#end pairs.
            depth += count_inline_directives(line, "#if ");
            depth -= count_inline_directives(line, "#end");
        }

        block.push(line);

        if depth == 0 {
            return (block, i);
        }

        i += 1;
    }

    // Unclosed block
    (block, i - 1)
}

fn count_inline_directives(s: &str, needle: &str) -> i32 {
    let mut count = 0i32;
    let mut rest = s;
    while let Some(idx) = rest.find(needle) {
        count += 1;
        rest = &rest[idx + needle.len()..];
    }
    count
}

/// Evaluate a conditional compilation condition
///
/// Supports:
/// - Simple identifiers: `jvm`, `sys`, `debug`
/// - Boolean OR: `java || cs`
/// - Boolean AND: `sys && debug`
/// - Parentheses: `(java || cs) && sys`
/// - Negation: `!jvm`
/// - Define values and comparisons: `level >= 3`, `theme == "dark"`
fn evaluate_condition(condition: &str, config: &PreprocessorConfig) -> bool {
    let tokens = tokenize_condition(condition);
    evaluate_tokens(&tokens, config)
}

#[derive(Debug, Clone, PartialEq)]
enum CondToken {
    Ident(String),
    Or,
    And,
    Not,
    LParen,
    RParen,
    Text(String),
    Number(f64),
    Compare(char, bool),
    Invalid,
}

fn tokenize_condition(condition: &str) -> Vec<CondToken> {
    let mut tokens = Vec::new();
    let mut chars = condition.chars().peekable();

    while let Some(ch) = chars.next() {
        match ch {
            ' ' | '\t' => continue,
            '(' => tokens.push(CondToken::LParen),
            ')' => tokens.push(CondToken::RParen),
            '!' if chars.peek() != Some(&'=') => tokens.push(CondToken::Not),
            '=' | '!' | '<' | '>' => {
                let equal = chars.peek() == Some(&'=');
                if equal {
                    chars.next();
                }
                if matches!(ch, '=' | '!') && !equal {
                    tokens.push(CondToken::Invalid);
                } else {
                    tokens.push(CondToken::Compare(ch, equal));
                }
            }
            '\'' | '"' => {
                let mut text = String::new();
                let mut closed = false;
                while let Some(next) = chars.next() {
                    if next == ch {
                        closed = true;
                        break;
                    }
                    if next == '\\' {
                        let Some(escaped) = chars.next() else {
                            break;
                        };
                        text.push(match escaped {
                            'n' => '\n',
                            'r' => '\r',
                            't' => '\t',
                            other => other,
                        });
                    } else {
                        text.push(next);
                    }
                }
                tokens.push(if closed {
                    CondToken::Text(text)
                } else {
                    CondToken::Invalid
                });
            }
            _ if ch.is_ascii_digit() || ch == '-' => {
                let mut number = ch.to_string();
                while chars
                    .peek()
                    .is_some_and(|c| c.is_ascii_digit() || matches!(c, '.' | 'e' | 'E' | '+' | '-'))
                {
                    number.push(chars.next().unwrap());
                }
                tokens.push(
                    number
                        .parse()
                        .map(CondToken::Number)
                        .unwrap_or(CondToken::Invalid),
                );
            }
            '|' if chars.peek() == Some(&'|') => {
                chars.next();
                tokens.push(CondToken::Or);
            }
            '&' if chars.peek() == Some(&'&') => {
                chars.next();
                tokens.push(CondToken::And);
            }
            _ if ch.is_alphabetic() || ch == '_' => {
                let mut ident = String::new();
                ident.push(ch);
                while let Some(&next_ch) = chars.peek() {
                    // Haxe define names contain dots: `target.threaded`,
                    // `target.atomics`, `target.unicode`. Splitting on the dot
                    // left a stray identifier that the old evaluator silently
                    // ignored and a strict parse rejects, flipping
                    // `#if (!target.threaded)` from true to false and changing
                    // the shape of every `sys/thread/*` class.
                    if next_ch.is_alphanumeric() || next_ch == '_' || next_ch == '.' {
                        ident.push(chars.next().unwrap());
                    } else {
                        break;
                    }
                }
                tokens.push(CondToken::Ident(ident));
            }
            _ => tokens.push(CondToken::Invalid),
        }
    }

    tokens
}

fn evaluate_tokens(tokens: &[CondToken], config: &PreprocessorConfig) -> bool {
    // Recursive descent with real precedence: or -> and -> unary -> primary.
    //
    // The previous version tested for `||`/`&&` BEFORE stripping parentheses and
    // split on them without tracking nesting, so `(a && b)` split into
    // `[LParen, a]` and `[b, RParen]`; the first fragment began with `(`, matched
    // no arm, and evaluated false. Every parenthesized condition satisfied by its
    // FIRST term was wrong — `#if (cpp || java)` was false on cpp. It only ever
    // appeared to work when the satisfying term happened to be last.
    let mut pos = 0usize;
    let value = parse_or(tokens, &mut pos, config);
    // Trailing junk means we failed to consume the condition; treat as false
    // rather than silently accepting a partial parse.
    if pos != tokens.len() {
        return false;
    }
    value
}

fn parse_or(tokens: &[CondToken], pos: &mut usize, config: &PreprocessorConfig) -> bool {
    let mut acc = parse_and(tokens, pos, config);
    while matches!(tokens.get(*pos), Some(CondToken::Or)) {
        *pos += 1;
        let rhs = parse_and(tokens, pos, config);
        acc = acc || rhs;
    }
    acc
}

fn parse_and(tokens: &[CondToken], pos: &mut usize, config: &PreprocessorConfig) -> bool {
    let mut acc = parse_unary(tokens, pos, config);
    while matches!(tokens.get(*pos), Some(CondToken::And)) {
        *pos += 1;
        let rhs = parse_unary(tokens, pos, config);
        acc = acc && rhs;
    }
    acc
}

fn parse_unary(tokens: &[CondToken], pos: &mut usize, config: &PreprocessorConfig) -> bool {
    if matches!(tokens.get(*pos), Some(CondToken::Not)) {
        *pos += 1;
        return !parse_unary(tokens, pos, config);
    }
    parse_primary(tokens, pos, config)
}

#[derive(PartialEq)]
enum ConditionValue {
    Missing,
    Flag(String),
    Text(String),
    Number(f64),
    Bool(bool),
}

impl ConditionValue {
    fn truthy(&self) -> bool {
        match self {
            Self::Missing => false,
            Self::Flag(_) => true,
            Self::Text(s) => !s.is_empty(),
            Self::Number(n) => *n != 0.0,
            Self::Bool(b) => *b,
        }
    }
    fn compare(&self, rhs: &Self) -> Option<std::cmp::Ordering> {
        match (self, rhs) {
            (Self::Missing, Self::Missing) => Some(std::cmp::Ordering::Equal),
            (Self::Flag(a) | Self::Text(a), Self::Flag(b) | Self::Text(b)) => Some(a.cmp(b)),
            (Self::Number(a), Self::Number(b)) => a.partial_cmp(b),
            (Self::Flag(a) | Self::Text(a), Self::Number(b)) => {
                a.parse::<f64>().ok()?.partial_cmp(b)
            }
            (Self::Number(a), Self::Flag(b) | Self::Text(b)) => {
                a.partial_cmp(&b.parse::<f64>().ok()?)
            }
            (Self::Bool(a), Self::Bool(b)) => Some(a.cmp(b)),
            _ => None,
        }
    }
}

fn condition_value(
    tokens: &[CondToken],
    pos: &mut usize,
    config: &PreprocessorConfig,
) -> Option<ConditionValue> {
    let value = match tokens.get(*pos)? {
        CondToken::Ident(name) if name == "true" => ConditionValue::Bool(true),
        CondToken::Ident(name) if name == "false" => ConditionValue::Bool(false),
        CondToken::Ident(name) if config.defines.contains(name) => ConditionValue::Flag(
            config
                .values
                .get(name)
                .cloned()
                .unwrap_or_else(|| "1".into()),
        ),
        CondToken::Ident(_) => ConditionValue::Missing,
        CondToken::Text(text) => ConditionValue::Text(text.clone()),
        CondToken::Number(number) => ConditionValue::Number(*number),
        _ => return None,
    };
    *pos += 1;
    Some(value)
}

fn parse_primary(tokens: &[CondToken], pos: &mut usize, config: &PreprocessorConfig) -> bool {
    if matches!(tokens.get(*pos), Some(CondToken::LParen)) {
        *pos += 1;
        let inner = parse_or(tokens, pos, config);
        if matches!(tokens.get(*pos), Some(CondToken::RParen)) {
            *pos += 1;
            return inner;
        }
        return false;
    }
    let Some(left) = condition_value(tokens, pos, config) else {
        return false;
    };
    if let Some(CondToken::Compare(operator, equal)) = tokens.get(*pos) {
        *pos += 1;
        let Some(right) = condition_value(tokens, pos, config) else {
            return false;
        };
        let order = left.compare(&right);
        return match operator {
            '=' => order == Some(std::cmp::Ordering::Equal),
            '!' => order != Some(std::cmp::Ordering::Equal),
            '<' => order.is_some_and(|o| o.is_lt() || (*equal && o.is_eq())),
            '>' => order.is_some_and(|o| o.is_gt() || (*equal && o.is_eq())),
            _ => false,
        };
    }
    left.truthy()
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_tab_after_if_separates_the_condition() {
        let config = PreprocessorConfig::default();
        let out = preprocess("a\n#if\tnosuch x #else y #end\nb", &config);
        assert!(out.contains('y') && !out.contains('#'), "{out}");
        let out = preprocess("#if\tnosuch\nx\n#else\ny\n#end", &config);
        assert!(
            out.contains('y') && !out.contains('x') && !out.contains('#'),
            "{out:?}"
        );
    }

    #[test]
    fn an_if_line_with_its_own_else_spans_lines() {
        let config = PreprocessorConfig::default();
        let source = "f()\n\t#if !nosuch; #else {\n\t\treturn 1;\n\t} #end\ng()";
        let out = preprocess(source, &config);
        assert!(out.contains("f()") && out.contains("g()"), "{out}");
        assert!(!out.contains('#') && !out.contains("return"), "{out}");
        assert_eq!(out.lines().count(), source.lines().count(), "{out}");
        let mut config = PreprocessorConfig::default();
        config.defines.insert("nosuch".into());
        let out = preprocess(source, &config);
        assert!(out.contains("return 1;") && !out.contains('#'), "{out}");
    }

    use super::*;

    fn cfg(defines: &[&str]) -> PreprocessorConfig {
        let mut c = PreprocessorConfig::default();
        for d in defines {
            c.defines.insert((*d).to_string());
        }
        c
    }

    #[test]
    fn valued_and_hyphenated_defines_select_the_requested_branch() {
        let mut config = PreprocessorConfig::default();
        for setting in ["window-lib=0.3.1", "level=4", "theme=dark", "zero=0"] {
            config.define(setting);
        }
        for condition in [
            "window_lib",
            "(window_lib == \"0.3.1\")",
            "(theme == 'dark' && level >= 4)",
            "(level < 5 && level != 3)",
            "zero",
            "(zero == 0)",
            "(!missing && theme != 'light')",
        ] {
            assert!(evaluate_condition(condition, &config), "{condition}");
        }
        for condition in [
            "(theme == 'light')",
            "(level > 4)",
            "(window_lib < \"0.3.0\")",
            "(level >=)",
        ] {
            assert!(!evaluate_condition(condition, &config), "{condition}");
        }
        let source = "#if (theme == \"dark\")\nclass Dark {}\n#else\nclass Light {}\n#end\n";
        let result = preprocess(source, &config);
        assert!(result.contains("class Dark"));
        assert!(!result.contains("class Light"));
        assert_eq!(source.lines().count(), result.lines().count());
    }

    /// Parenthesized conditions used to be split on `||`/`&&` BEFORE the parens
    /// were stripped, so the first fragment began with `(` and evaluated false.
    /// Anything satisfied by its FIRST term was wrong; it only looked correct
    /// when the satisfying term happened to be last.
    #[test]
    fn paren_condition_satisfied_by_first_term() {
        let c = cfg(&["cpp"]);
        assert!(evaluate_condition("(cpp || java)", &c));
        assert!(evaluate_condition("(java || cpp)", &c));
        assert!(evaluate_condition("(java || cs || hl || cpp)", &c));
        assert!(!evaluate_condition("(java || cs || hl)", &c));
    }

    #[test]
    fn paren_and_and_negation() {
        let c = cfg(&["rayzor", "llvm"]);
        assert!(evaluate_condition("(rayzor && llvm)", &c));
        assert!(evaluate_condition("(rayzor && !nosuch)", &c));
        assert!(!evaluate_condition("(rayzor && nosuch)", &c));
        assert!(evaluate_condition("(rayzor || nosuch)", &c));
    }

    /// An inline `#if` whose `#end` is on a later line keeps its active arm
    /// and the line count.
    #[test]
    fn inline_conditional_across_lines() {
        let src = "var l = #if neko v.length #else get(v,\n\t\"length\") #end;\nnext();";
        let out = preprocess(src, &cfg(&["neko"]));
        assert!(!out.contains('#'), "{out}");
        assert!(out.contains("v.length"), "{out}");
        assert_eq!(out.lines().count(), 3, "{out}");
        let out = preprocess(src, &cfg(&[]));
        assert!(
            out.contains("get(v,") && out.contains("\"length\")"),
            "{out}"
        );
    }

    /// `&&` binds tighter than `||`.
    #[test]
    fn operator_precedence() {
        let c = cfg(&["a", "c"]);
        // a || (b && d) == true, and must not parse as (a || b) && d == false
        assert!(evaluate_condition("a || b && d", &c));
        assert!(evaluate_condition("(a || b) && c", &c));
        assert!(!evaluate_condition("(a && b) || d", &c));
    }

    /// Haxe define names contain dots (`target.threaded`, `target.atomics`).
    /// Splitting on the dot left a stray identifier: the loose evaluator
    /// ignored it, a strict parse rejected the whole condition, and
    /// `#if (!target.threaded)` flipped true -> false — silently changing the
    /// shape of every `sys/thread/*` class.
    #[test]
    fn dotted_define_names() {
        let mut c = cfg(&["eval", "rayzor"]);
        c.defines.remove("target.threaded");
        assert!(evaluate_condition("(!target.threaded)", &c));
        assert!(evaluate_condition("!(target.atomics)", &c));
        assert!(!evaluate_condition("target.threaded", &c));
        let t = cfg(&["target.threaded"]);
        assert!(evaluate_condition("target.threaded", &t));
        assert!(!evaluate_condition("(!target.threaded)", &t));
        assert!(evaluate_condition("(target.threaded && !cppia)", &t));
    }

    #[test]
    fn nested_parens() {
        let c = cfg(&["sys", "cpp"]);
        assert!(evaluate_condition("((cpp || java) && sys)", &c));
        assert!(!evaluate_condition("((java || cs) && sys)", &c));
    }

    #[test]
    fn test_simple_condition_true() {
        let mut config = PreprocessorConfig::default();
        config.defines.insert("test".to_string());

        assert!(evaluate_condition("test", &config));
    }

    #[test]
    fn test_simple_condition_false() {
        let config = PreprocessorConfig::default();
        assert!(!evaluate_condition("jvm", &config));
    }

    #[test]
    fn test_or_condition() {
        let mut config = PreprocessorConfig::default();
        config.defines.insert("rayzor".to_string());

        assert!(evaluate_condition("jvm || rayzor", &config));
        assert!(evaluate_condition("rayzor || jvm", &config));
        assert!(!evaluate_condition("jvm || cpp", &config));
    }

    #[test]
    fn test_and_condition() {
        let mut config = PreprocessorConfig::default();
        config.defines.insert("rayzor".to_string());
        config.defines.insert("sys".to_string());

        assert!(evaluate_condition("rayzor && sys", &config));
        assert!(!evaluate_condition("rayzor && jvm", &config));
    }

    #[test]
    fn test_preprocess_simple() {
        let source = r#"
#if jvm
@:runtimeValue
#end
@:coreType abstract Void {}
"#;

        let config = PreprocessorConfig::default();
        let result = preprocess(source, &config);

        // jvm block should be removed
        assert!(!result.contains("@:runtimeValue"));
        assert!(result.contains("@:coreType abstract Void"));
    }

    #[test]
    fn test_preprocess_keeps_rayzor_code() {
        let source = r#"
#if rayzor
var x = 42;
#end
"#;

        let config = PreprocessorConfig::default();
        let result = preprocess(source, &config);

        // rayzor block should be kept
        assert!(result.contains("var x = 42"));
    }

    #[test]
    fn every_kept_line_stays_at_its_source_line() {
        let src = "a\n#if missing\nb\nc\n#elseif sys\nd\n  #if missing\n  e\n  #else\n  f\n  #end\n#else\ng\n#end\nh\n";
        let out = preprocess(src, &cfg(&[]));
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines.len(), src.lines().count(), "{out:?}");
        for kept in ["a", "d", "  f", "h"] {
            let at = src.lines().position(|l| l == kept).unwrap();
            assert_eq!(lines[at], kept, "{out:?}");
        }
        for dropped in ["b", "c", "  e", "g"] {
            assert!(!lines.contains(&dropped), "{out:?}");
        }
    }

    #[test]
    fn test_inline_conditional_elseif_chain() {
        let config = PreprocessorConfig::default();
        let out = process_inline_conditionals(
            "var b:#if js js.lib.Uint8Array #elseif hl hl.Bytes #else BytesData #end;",
            &config,
        );
        assert_eq!(out, "var b:BytesData;");
        let mut hl = PreprocessorConfig::default();
        hl.defines.insert("hl".to_string());
        let out = process_inline_conditionals(
            "var b:#if js js.lib.Uint8Array #elseif hl hl.Bytes #else BytesData #end;",
            &hl,
        );
        assert_eq!(out, "var b:hl.Bytes;");
    }

    #[test]
    fn test_inline_conditional_else_branch() {
        let source = r#"return #if flash __global__["isFinite"](i); #else false; #end"#;

        let config = PreprocessorConfig::default();
        let result = preprocess(source, &config);

        // flash is not defined, so else branch should be kept
        assert!(result.contains("return false"));
        assert!(!result.contains("__global__"));
        assert!(!result.contains("#if"));
        assert!(!result.contains("#else"));
        assert!(!result.contains("#end"));
    }

    #[test]
    fn test_inline_conditional_if_branch() {
        let mut config = PreprocessorConfig::default();
        config.defines.insert("flash".to_string());

        let source = r#"return #if flash __global__["isFinite"](i); #else false; #end"#;
        let result = preprocess(source, &config);

        println!("Result: {}", result);

        // flash is defined, so if branch should be kept
        assert!(
            result.contains(r#"__global__["isFinite"](i)"#),
            "Result was: {}",
            result
        );
        assert!(!result.contains("false"), "Result was: {}", result);
        assert!(!result.contains("#if"), "Result was: {}", result);
    }

    #[test]
    fn test_inline_conditional_in_function() {
        let source = r#"
Math.isFinite = function(i) {
    return #if flash __global__["isFinite"](i); #else false; #end
};
"#;

        let config = PreprocessorConfig::default();
        let result = preprocess(source, &config);

        // Should have the else branch
        assert!(result.contains("return false"));
        assert!(!result.contains("__global__"));
    }

    #[test]
    fn test_block_conditional_inside_untyped() {
        let source = r#"
untyped {
    #if flash
    NaN = __global__["Number"].NaN;
    #else
    Math.NaN = Number["NaN"];
    #end
}
"#;

        let config = PreprocessorConfig::default();
        let result = preprocess(source, &config);

        println!("Result: {}", result);

        // flash is not defined, so else branch should be kept
        assert!(result.contains("Math.NaN"));
        assert!(!result.contains("__global__"));
        assert!(!result.contains("#if"));
    }

    #[test]
    fn test_inline_conditional_in_modifier_position() {
        // Pattern from UInt.hx: private static #if !js inline #end function gt(...)
        // Note: UInt.hx has a TAB before "private"
        let source = "\tprivate static #if !js inline #end function gt(a:UInt, b:UInt):Bool {";

        let config = PreprocessorConfig::default();
        let result = preprocess(source, &config);

        println!("Result: '{}'", result);

        // !js is true (js is not defined), so inline should be kept
        assert!(result.contains("inline"), "Result was: '{}'", result);
        assert!(
            result.contains("inline function"),
            "Result was: '{}'",
            result
        );
        assert!(!result.contains("#if"), "Result was: '{}'", result);
    }

    #[test]
    fn test_inline_conditional_in_modifier_position_false() {
        // Same pattern but with js defined
        let source = r#"private static #if !js inline #end function gt(a:UInt, b:UInt):Bool {"#;

        let mut config = PreprocessorConfig::default();
        config.defines.insert("js".to_string());
        let result = preprocess(source, &config);

        println!("Result: {}", result);

        // !js is false (js IS defined), so inline should be removed
        assert!(!result.contains("inline"), "Result was: {}", result);
        assert!(
            result.contains("private static  function"),
            "Result was: {}",
            result
        );
        assert!(!result.contains("#if"), "Result was: {}", result);
    }

    #[test]
    fn test_block_conditional_with_comment() {
        // Block conditional with doc comment inside
        let source = r#"
#if flash
/**
    Flash implementation
**/
abstract UInt {}
#else
/**
    Generic implementation
**/
abstract UInt(Int) {}
#end
"#;

        let config = PreprocessorConfig::default();
        let result = preprocess(source, &config);

        println!("Result: {}", result);

        // flash is not defined, so else branch should be kept
        assert!(
            result.contains("Generic implementation"),
            "Result was: {}",
            result
        );
        assert!(
            !result.contains("Flash implementation"),
            "Result was: {}",
            result
        );
        assert!(
            result.contains("abstract UInt(Int)"),
            "Result was: {}",
            result
        );
    }

    #[test]
    fn test_stringtools_complex_condition() {
        // Pattern from StringTools.hx: complex OR condition with parentheses
        let source = r#"public static #if (cs || java || python || (js && js_es >= 6)) inline #end function startsWith(s:String, start:String):Bool {"#;

        let config = PreprocessorConfig::default(); // rayzor defined, none of cs/java/python/js
        let result = preprocess(source, &config);

        println!("Result: '{}'", result);

        // None of cs, java, python, js are defined, so inline should be REMOVED
        assert!(
            !result.contains("inline"),
            "inline should be removed. Result was: '{}'",
            result
        );
        assert!(
            result.contains("public static  function startsWith"),
            "Result was: '{}'",
            result
        );
        assert!(result.contains("s:String"), "Result was: '{}'", result);
        assert!(!result.contains("#if"), "Result was: '{}'", result);
    }
}

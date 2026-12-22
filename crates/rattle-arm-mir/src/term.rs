//! Parser for AnTT `nf --whole` normal-form terms.

use std::fmt;

/// A parsed AnTT normal-form term.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Term {
    /// An identifier, possibly dotted (e.g. `RattleLanguage.Syntax.u32`).
    Ident(String),
    /// A non-negative integer literal (up to 128 bits).
    Nat(u128),
    /// A negative integer literal if printed directly.
    Int(i128),
    /// A double-quoted string literal.
    Str(String),
    /// Empty list `[]`.
    Nil,
    /// Proper cons-list `a ∷ b ∷ []`, stored flat to avoid deep recursion.
    List(Vec<Term>),
    /// Improper cons `a ∷ b` where `b` is not `[]` or a proper list.
    Cons(Box<Term>, Box<Term>),
    /// Tuple `(a, b, ...)`.
    Tuple(Vec<Term>),
    /// Record `record { field = val; ... }`.
    Record(Vec<(String, Term)>),
    /// Function or constructor application `head arg1 arg2 ...`.
    App(Box<Term>, Vec<Term>),
}

/// Error returned when parsing an AnTT term fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub offset: usize,
    pub message: String,
}

impl ParseError {
    fn new(offset: usize, message: impl Into<String>) -> Self {
        Self {
            offset,
            message: message.into(),
        }
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "parse error at byte {}: {}", self.offset, self.message)
    }
}

impl std::error::Error for ParseError {}

/// Strip a dotted module prefix from an AnTT identifier.
///
/// For example, `RattleLanguage.Syntax.add` becomes `add`.
pub fn strip_prefix(name: &str) -> &str {
    name.rsplit('.').next().unwrap_or(name)
}

impl Term {
    /// Return the full identifier string if this term is an `Ident`.
    pub fn as_ident(&self) -> Option<&str> {
        match self {
            Term::Ident(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Return the unqualified (prefix-stripped) identifier if this term is an `Ident`.
    pub fn as_short_ident(&self) -> Option<&str> {
        self.as_ident().map(strip_prefix)
    }

    /// Extract the unqualified constructor/head name and its argument slice.
    ///
    /// Works for both nullary constructors (`Term::Ident`) and applied constructors (`Term::App`).
    pub fn tag_and_args(&self) -> Option<(&str, &[Term])> {
        match self {
            Term::Ident(s) => Some((strip_prefix(s), &[])),
            Term::App(head, args) => head.as_ident().map(|s| (strip_prefix(s), args.as_slice())),
            _ => None,
        }
    }

    /// Return the elements of a proper list (`[]` or `a ∷ b ∷ []`).
    pub fn as_list(&self) -> Option<&[Term]> {
        match self {
            Term::Nil => Some(&[]),
            Term::List(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    /// Return the fields of a `record { ... }` term.
    pub fn as_record(&self) -> Option<&[(String, Term)]> {
        match self {
            Term::Record(fields) => Some(fields.as_slice()),
            _ => None,
        }
    }

    /// Look up a single field in a `record { ... }` term.
    pub fn record_field(&self, name: &str) -> Option<&Term> {
        self.as_record()?
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v)
    }

    /// Return the elements of a tuple `(a, b, ...)`.
    pub fn as_tuple(&self) -> Option<&[Term]> {
        match self {
            Term::Tuple(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    /// Extract an unsigned 64-bit integer.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Term::Nat(n) => u64::try_from(*n).ok(),
            Term::Int(n) => u64::try_from(*n).ok(),
            _ => None,
        }
    }

    /// Extract an unsigned 128-bit integer.
    pub fn as_u128(&self) -> Option<u128> {
        match self {
            Term::Nat(n) => Some(*n),
            Term::Int(n) => u128::try_from(*n).ok(),
            _ => None,
        }
    }

    /// Extract a signed 128-bit integer.
    ///
    /// Handles direct numeric literals (`Nat`/`Int`) as well as AnTT's `RattleIntegers.Integer.ℤ`
    /// constructors `pos n` and `negsuc n` (which represents `-(n + 1)`).
    pub fn as_i128(&self) -> Option<i128> {
        match self {
            Term::Nat(n) => i128::try_from(*n).ok(),
            Term::Int(n) => Some(*n),
            _ => {
                let (tag, args) = self.tag_and_args()?;
                match (tag, args) {
                    ("pos", [n]) => n.as_u128().and_then(|v| i128::try_from(v).ok()),
                    ("negsuc", [n]) => {
                        let v = n.as_u128()?;
                        let v_i128 = i128::try_from(v).ok()?;
                        (-1_i128).checked_sub(v_i128)
                    }
                    _ => None,
                }
            }
        }
    }

    /// Extract a boolean (`std.Bool.true` / `std.Bool.false` / `true` / `false`).
    pub fn as_bool(&self) -> Option<bool> {
        match self.as_short_ident()? {
            "true" => Some(true),
            "false" => Some(false),
            _ => None,
        }
    }

    /// Extract a UTF-8 string.
    ///
    /// Accepts both double-quoted string literals (`Term::Str`) and Rattle's `Text` encoding
    /// (`List ℕ` of UTF-8 byte values, e.g. `97 ∷ 112 ∷ 112 ∷ []` or `[]`).
    pub fn as_string(&self) -> Option<String> {
        match self {
            Term::Str(s) => Some(s.clone()),
            Term::Nil => Some(String::new()),
            Term::List(items) => {
                let mut bytes = Vec::with_capacity(items.len());
                for item in items {
                    let b = item.as_u64().and_then(|n| u8::try_from(n).ok())?;
                    bytes.push(b);
                }
                String::from_utf8(bytes).ok()
            }
            _ => None,
        }
    }

    /// Produce a concise single-line summary for error messages.
    pub fn short_display(&self) -> String {
        match self {
            Term::Ident(s) => s.clone(),
            Term::Nat(n) => n.to_string(),
            Term::Int(n) => n.to_string(),
            Term::Str(s) => format!("{s:?}"),
            Term::Nil => "[]".to_string(),
            Term::List(items) => format!("[<{} items>]", items.len()),
            Term::Cons(_, _) => "<cons>".to_string(),
            Term::Tuple(items) => format!("(<{} items>)", items.len()),
            Term::Record(fields) => {
                let names: Vec<&str> = fields.iter().map(|(k, _)| k.as_str()).collect();
                format!("record {{ {} }}", names.join("; "))
            }
            Term::App(head, args) => {
                format!("({} <{} args>)", head.short_display(), args.len())
            }
        }
    }
}

/// Parse an AnTT normal-form term from `input`.
pub fn parse_term(input: &str) -> Result<Term, ParseError> {
    let tokens = tokenize(input)?;
    let mut parser = Parser {
        tokens: &tokens,
        pos: 0,
        end_offset: input.len(),
    };
    let term = parser.parse_expr()?;
    if let Some(tok) = parser.peek() {
        return Err(ParseError::new(
            tok.offset,
            format!("unexpected trailing token {:?}", tok.kind),
        ));
    }
    Ok(term)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Token {
    kind: TokenKind,
    offset: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TokenKind {
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Semicolon,
    Comma,
    Equals,
    Cons, // ∷ (\u{2237})
    Ident(String),
    Nat(u128),
    Int(i128),
    Str(String),
}

fn is_delimiter(c: char) -> bool {
    c.is_whitespace()
        || matches!(
            c,
            '(' | ')' | '{' | '}' | '[' | ']' | ';' | ',' | '=' | '"' | '∷'
        )
}

fn tokenize(input: &str) -> Result<Vec<Token>, ParseError> {
    let mut tokens = Vec::new();
    let bytes = input.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        let ch = input[i..].chars().next().unwrap();
        if ch.is_whitespace() {
            i += ch.len_utf8();
            continue;
        }
        // Skip `--` line comments if present.
        if ch == '-' && input[i..].starts_with("--") {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }

        let start = i;
        if let Some(kind) = match ch {
            '(' => Some(TokenKind::LParen),
            ')' => Some(TokenKind::RParen),
            '{' => Some(TokenKind::LBrace),
            '}' => Some(TokenKind::RBrace),
            '[' => Some(TokenKind::LBracket),
            ']' => Some(TokenKind::RBracket),
            ';' => Some(TokenKind::Semicolon),
            ',' => Some(TokenKind::Comma),
            '=' => Some(TokenKind::Equals),
            '∷' => Some(TokenKind::Cons),
            _ => None,
        } {
            tokens.push(Token {
                kind,
                offset: start,
            });
            i += ch.len_utf8();
            continue;
        }

        match ch {
            '"' => {
                i += 1;
                let mut s = String::new();
                let mut closed = false;
                while i < bytes.len() {
                    let c = input[i..].chars().next().unwrap();
                    i += c.len_utf8();
                    match c {
                        '"' => {
                            closed = true;
                            break;
                        }
                        '\\' => {
                            let esc = input[i..]
                                .chars()
                                .next()
                                .ok_or_else(|| ParseError::new(i, "unterminated string escape"))?;
                            i += esc.len_utf8();
                            match esc {
                                '"' => s.push('"'),
                                '\\' => s.push('\\'),
                                'n' => s.push('\n'),
                                'r' => s.push('\r'),
                                't' => s.push('\t'),
                                '0' => s.push('\0'),
                                '\'' => s.push('\''),
                                'x' => {
                                    let (Some(&b0), Some(&b1)) = (bytes.get(i), bytes.get(i + 1))
                                    else {
                                        return Err(ParseError::new(
                                            i,
                                            "incomplete \\x escape in string",
                                        ));
                                    };
                                    if !b0.is_ascii_hexdigit() || !b1.is_ascii_hexdigit() {
                                        return Err(ParseError::new(
                                            i,
                                            "invalid \\x hex escape in string",
                                        ));
                                    }
                                    let hex = &input[i..i + 2];
                                    let val = u8::from_str_radix(hex, 16).map_err(|_| {
                                        ParseError::new(i, format!("invalid \\x escape: {hex}"))
                                    })?;
                                    s.push(val as char);
                                    i += 2;
                                }
                                'u' => {
                                    if !input[i..].starts_with('{') {
                                        return Err(ParseError::new(
                                            i,
                                            "expected '{' after \\u escape",
                                        ));
                                    }
                                    i += 1;
                                    let hex_start = i;
                                    while i < bytes.len() && bytes[i] != b'}' {
                                        i += 1;
                                    }
                                    if i >= bytes.len() {
                                        return Err(ParseError::new(
                                            hex_start,
                                            "unterminated \\u{...} escape",
                                        ));
                                    }
                                    let hex = &input[hex_start..i];
                                    i += 1; // skip '}'
                                    let code = u32::from_str_radix(hex, 16).map_err(|_| {
                                        ParseError::new(
                                            hex_start,
                                            format!("invalid \\u escape: {hex}"),
                                        )
                                    })?;
                                    let decoded = char::from_u32(code).ok_or_else(|| {
                                        ParseError::new(
                                            hex_start,
                                            format!("invalid unicode scalar: {hex}"),
                                        )
                                    })?;
                                    s.push(decoded);
                                }
                                other => {
                                    return Err(ParseError::new(
                                        i,
                                        format!("unknown escape sequence '\\{other}'"),
                                    ));
                                }
                            }
                        }
                        other => s.push(other),
                    }
                }
                if !closed {
                    return Err(ParseError::new(start, "unterminated string literal"));
                }
                tokens.push(Token {
                    kind: TokenKind::Str(s),
                    offset: start,
                });
            }
            c if c.is_ascii_digit() => {
                while i < bytes.len() {
                    let next = input[i..].chars().next().unwrap();
                    if is_delimiter(next) {
                        break;
                    }
                    i += next.len_utf8();
                }
                let slice = &input[start..i];
                let clean = slice.replace('_', "");
                let val = if let Some(hex) = clean
                    .strip_prefix("0x")
                    .or_else(|| clean.strip_prefix("0X"))
                {
                    u128::from_str_radix(hex, 16)
                } else {
                    clean.parse::<u128>()
                }
                .map_err(|_| {
                    ParseError::new(start, format!("invalid natural literal `{slice}`"))
                })?;
                tokens.push(Token {
                    kind: TokenKind::Nat(val),
                    offset: start,
                });
            }
            '-' if input[i + 1..]
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_digit()) =>
            {
                i += 1;
                while i < bytes.len() {
                    let next = input[i..].chars().next().unwrap();
                    if is_delimiter(next) {
                        break;
                    }
                    i += next.len_utf8();
                }
                let slice = &input[start..i];
                let val = slice.replace('_', "").parse::<i128>().map_err(|_| {
                    ParseError::new(start, format!("invalid integer literal `{slice}`"))
                })?;
                tokens.push(Token {
                    kind: TokenKind::Int(val),
                    offset: start,
                });
            }
            _ => {
                while i < bytes.len() {
                    let next = input[i..].chars().next().unwrap();
                    if is_delimiter(next) {
                        break;
                    }
                    i += next.len_utf8();
                }
                tokens.push(Token {
                    kind: TokenKind::Ident(input[start..i].to_string()),
                    offset: start,
                });
            }
        }
    }

    Ok(tokens)
}

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    end_offset: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&'a Token> {
        self.tokens.get(self.pos)
    }

    fn peek_next(&self) -> Option<&'a Token> {
        self.tokens.get(self.pos + 1)
    }

    fn next(&mut self) -> Option<&'a Token> {
        let tok = self.tokens.get(self.pos)?;
        self.pos += 1;
        Some(tok)
    }

    fn current_offset(&self) -> usize {
        self.peek().map_or(self.end_offset, |t| t.offset)
    }

    fn expect(&mut self, expected: &TokenKind) -> Result<(), ParseError> {
        match self.next() {
            Some(tok) if &tok.kind == expected => Ok(()),
            Some(tok) => Err(ParseError::new(
                tok.offset,
                format!("expected {:?}, found {:?}", expected, tok.kind),
            )),
            None => Err(ParseError::new(
                self.end_offset,
                format!("expected {:?}, found end of input", expected),
            )),
        }
    }

    /// `expr := app ('∷' app)*` (right-associative cons).
    fn parse_expr(&mut self) -> Result<Term, ParseError> {
        let first = self.parse_app()?;
        if !matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Cons)) {
            return Ok(first);
        }

        let mut parts = vec![first];
        while matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Cons)) {
            self.next();
            parts.push(self.parse_app()?);
        }

        let tail = parts.pop().unwrap();
        match tail {
            Term::Nil => Ok(Term::List(parts)),
            Term::List(mut rest) => {
                parts.append(&mut rest);
                Ok(Term::List(parts))
            }
            other => {
                let mut acc = other;
                for elem in parts.into_iter().rev() {
                    acc = Term::Cons(Box::new(elem), Box::new(acc));
                }
                Ok(acc)
            }
        }
    }

    /// `app := atom+`
    fn parse_app(&mut self) -> Result<Term, ParseError> {
        let head = self.parse_atom()?;
        let mut args = Vec::new();
        while self.can_start_atom() {
            args.push(self.parse_atom()?);
        }
        if args.is_empty() {
            Ok(head)
        } else {
            Ok(Term::App(Box::new(head), args))
        }
    }

    fn can_start_atom(&self) -> bool {
        matches!(
            self.peek().map(|t| &t.kind),
            Some(
                TokenKind::LParen
                    | TokenKind::LBracket
                    | TokenKind::Ident(_)
                    | TokenKind::Nat(_)
                    | TokenKind::Int(_)
                    | TokenKind::Str(_)
            )
        )
    }

    fn parse_atom(&mut self) -> Result<Term, ParseError> {
        let tok = self
            .peek()
            .ok_or_else(|| ParseError::new(self.end_offset, "unexpected end of input"))?;

        match &tok.kind {
            TokenKind::Ident(s) if s == "record" => {
                if matches!(self.peek_next().map(|t| &t.kind), Some(TokenKind::LBrace)) {
                    self.parse_record()
                } else {
                    self.next();
                    Ok(Term::Ident(s.clone()))
                }
            }
            TokenKind::Ident(s) => {
                self.next();
                Ok(Term::Ident(s.clone()))
            }
            TokenKind::Nat(n) => {
                self.next();
                Ok(Term::Nat(*n))
            }
            TokenKind::Int(n) => {
                self.next();
                Ok(Term::Int(*n))
            }
            TokenKind::Str(s) => {
                self.next();
                Ok(Term::Str(s.clone()))
            }
            TokenKind::LBracket => self.parse_bracket_list(),
            TokenKind::LParen => self.parse_paren_or_tuple(),
            other => Err(ParseError::new(
                tok.offset,
                format!("unexpected token {other:?}, expected term"),
            )),
        }
    }

    fn parse_bracket_list(&mut self) -> Result<Term, ParseError> {
        self.expect(&TokenKind::LBracket)?;
        if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::RBracket)) {
            self.next();
            return Ok(Term::Nil);
        }
        let mut items = vec![self.parse_expr()?];
        while matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Comma)) {
            self.next();
            if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::RBracket)) {
                break;
            }
            items.push(self.parse_expr()?);
        }
        self.expect(&TokenKind::RBracket)?;
        Ok(Term::List(items))
    }

    fn parse_paren_or_tuple(&mut self) -> Result<Term, ParseError> {
        self.expect(&TokenKind::LParen)?;
        if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::RParen)) {
            self.next();
            return Ok(Term::Tuple(Vec::new()));
        }
        let first = self.parse_expr()?;
        if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Comma)) {
            let mut items = vec![first];
            while matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Comma)) {
                self.next();
                if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::RParen)) {
                    break;
                }
                items.push(self.parse_expr()?);
            }
            self.expect(&TokenKind::RParen)?;
            Ok(Term::Tuple(items))
        } else {
            self.expect(&TokenKind::RParen)?;
            Ok(first)
        }
    }

    fn parse_record(&mut self) -> Result<Term, ParseError> {
        self.next(); // consume `record`
        self.expect(&TokenKind::LBrace)?;
        let mut fields = Vec::new();
        while !matches!(self.peek().map(|t| &t.kind), Some(TokenKind::RBrace)) {
            let name = match self.next() {
                Some(Token {
                    kind: TokenKind::Ident(s),
                    ..
                }) => s.clone(),
                Some(tok) => {
                    return Err(ParseError::new(
                        tok.offset,
                        format!("expected record field name, found {:?}", tok.kind),
                    ));
                }
                None => {
                    return Err(ParseError::new(
                        self.current_offset(),
                        "unterminated record literal",
                    ));
                }
            };
            self.expect(&TokenKind::Equals)?;
            let value = self.parse_expr()?;
            fields.push((name, value));
            if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Semicolon)) {
                self.next();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RBrace)?;
        Ok(Term::Record(fields))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_identifiers_numbers_and_strings() {
        assert_eq!(
            parse_term("RattleLanguage.Syntax.u32").unwrap(),
            Term::Ident("RattleLanguage.Syntax.u32".into())
        );
        assert_eq!(strip_prefix("RattleLanguage.Syntax.u32"), "u32");
        assert_eq!(parse_term("42").unwrap(), Term::Nat(42));
        assert_eq!(
            parse_term("0xFFFFFFFFFFFFFFFF").unwrap(),
            Term::Nat(u64::MAX as u128)
        );
        assert_eq!(parse_term("-7").unwrap(), Term::Int(-7));
        assert_eq!(
            parse_term(r#""hello \"world\"\n\t\x41\u{2237}""#).unwrap(),
            Term::Str("hello \"world\"\n\tA∷".into())
        );
    }

    #[test]
    fn parses_cons_lists_and_text_strings() {
        let t = parse_term("97 ∷ 112 ∷ 112 ∷ []").unwrap();
        assert_eq!(t.as_string().as_deref(), Some("app"));
        assert_eq!(t.as_list().unwrap().len(), 3);

        let empty = parse_term("[]").unwrap();
        assert_eq!(empty.as_list().unwrap().len(), 0);
        assert_eq!(empty.as_string().as_deref(), Some(""));

        let nested = parse_term("(1 ∷ 2 ∷ []) ∷ (3 ∷ []) ∷ []").unwrap();
        let outer = nested.as_list().unwrap();
        assert_eq!(outer.len(), 2);
        assert_eq!(outer[0].as_list().unwrap().len(), 2);
        assert_eq!(outer[1].as_list().unwrap().len(), 1);

        let improper = parse_term("1 ∷ tail").unwrap();
        assert_eq!(
            improper,
            Term::Cons(Box::new(Term::Nat(1)), Box::new(Term::Ident("tail".into())))
        );
    }

    #[test]
    fn parses_tuples_records_and_applications() {
        let t = parse_term(
            "record {failures = []; names = (14, 97 ∷ 112 ∷ 112 ∷ []) ∷ []; count = foo (bar 1 2) 3}",
        )
        .unwrap();
        let names = t.record_field("names").unwrap().as_list().unwrap();
        assert_eq!(names.len(), 1);
        let pair = names[0].as_tuple().unwrap();
        assert_eq!(pair[0].as_u64(), Some(14));
        assert_eq!(pair[1].as_string().as_deref(), Some("app"));

        let count = t.record_field("count").unwrap();
        let (tag, args) = count.tag_and_args().unwrap();
        assert_eq!(tag, "foo");
        assert_eq!(args.len(), 2);
        assert_eq!(args[1].as_u64(), Some(3));
    }

    #[test]
    fn decodes_signed_integer_constructors() {
        assert_eq!(
            parse_term("RattleIntegers.Integer.pos 15")
                .unwrap()
                .as_i128(),
            Some(15)
        );
        assert_eq!(
            parse_term("RattleIntegers.Integer.negsuc 0")
                .unwrap()
                .as_i128(),
            Some(-1)
        );
        assert_eq!(
            parse_term("RattleIntegers.Integer.negsuc 9")
                .unwrap()
                .as_i128(),
            Some(-10)
        );
    }

    #[test]
    fn handles_deep_cons_lists_without_stack_overflow() {
        let mut s = String::new();
        for i in 0..5000 {
            s.push_str(&format!("{i} ∷ "));
        }
        s.push_str("[]");
        let t = parse_term(&s).unwrap();
        assert_eq!(t.as_list().unwrap().len(), 5000);
    }

    #[test]
    fn rejects_malformed_terms() {
        assert!(parse_term("(1, 2").is_err());
        assert!(parse_term("record { a = }").is_err());
        assert!(parse_term("\"unterminated").is_err());
        assert!(parse_term("1 2 )").is_err());
        assert!(parse_term(r#""\xé""#).is_err());
        assert!(parse_term(r#""\x1é""#).is_err());
        assert!(parse_term(r#""\x""#).is_err());
    }
}

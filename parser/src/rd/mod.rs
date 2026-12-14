//! Recursive Descent Parser for Haxe
//!
//! Hand-written parser that consumes a TokenStream and produces the same
//! AST types as the nom-based parser. No backtracking, O(n) parsing.

pub mod decls;
pub mod error;
pub mod expr;
pub mod types;

use crate::haxe_ast::*;
use crate::lexer::Lexer;
use crate::token::TokenKind;
use crate::token_stream::TokenStream;
use error::ParseError;

/// Parse a Haxe source file using the recursive descent parser.
pub fn rd_parse(
    source: &str,
    file_name: &str,
    is_import_file: bool,
    debug: bool,
) -> Result<HaxeFile, Vec<ParseError>> {
    let tokens = Lexer::new(source).tokenize().map_err(|e| {
        vec![ParseError::new(
            &e.message,
            Span::new(e.offset, e.offset + 1),
        )]
    })?;

    let mut stream = TokenStream::new(&tokens, source);
    let mut parser = RdParser::new(&mut stream, source, file_name);
    let file = parser.parse_file(debug, is_import_file)?;
    Ok(file)
}

/// Parse one metadata entry without inventing a declaration around it.
pub fn rd_parse_metadata(source: &str) -> Result<Metadata, ParseError> {
    let tokens = Lexer::new(source)
        .tokenize()
        .map_err(|e| ParseError::new(&e.message, Span::new(e.offset, e.offset + 1)))?;
    let mut stream = TokenStream::new(&tokens, source);
    if !stream.at_any(&[TokenKind::At, TokenKind::AtColon]) {
        return Err(ParseError::new("expected metadata", stream.peek().span));
    }
    let metadata = RdParser::new(&mut stream, source, "").parse_metadata(false)?;
    if !stream.is_eof() {
        return Err(ParseError::new(
            "unexpected text after metadata",
            stream.peek().span,
        ));
    }
    Ok(metadata)
}

/// The recursive descent parser state.
pub struct RdParser<'a, 'b> {
    pub(crate) stream: &'a mut TokenStream<'b>,
    pub(crate) source: &'b str,
    pub(crate) file_name: String,
    pub(crate) errors: Vec<ParseError>,
    /// How many `macro` quotes enclose what is being parsed; code in a quote is
    /// the program's own, so `__name__(..)` there is a call, not a target's code block.
    pub(crate) quote_depth: usize,
}

impl<'a, 'b> RdParser<'a, 'b> {
    pub fn new(stream: &'a mut TokenStream<'b>, source: &'b str, file_name: &str) -> Self {
        Self {
            stream,
            source,
            file_name: file_name.to_string(),
            errors: Vec::new(),
            quote_depth: 0,
        }
    }

    /// Parse a complete Haxe file.
    pub fn parse_file(
        &mut self,
        debug: bool,
        is_import_file: bool,
    ) -> Result<HaxeFile, Vec<ParseError>> {
        let start = self.stream.current_offset();

        // Package declaration — forbidden in import.hx
        let package = if self.stream.at(TokenKind::KwPackage) {
            if is_import_file {
                return Err(vec![ParseError::new(
                    "import.hx files must not contain package declarations",
                    Span::new(start, start + 7),
                )]);
            }
            // The root package is the same as no declaration.
            Some(self.parse_package()?).filter(|package| !package.path.is_empty())
        } else {
            None
        };

        let mut imports = Vec::new();
        let mut usings = Vec::new();
        let mut declarations = Vec::new();
        let mut module_fields = Vec::new();

        // Parse top-level elements
        while !self.stream.is_eof() {
            // Import
            if self.stream.at(TokenKind::KwImport) {
                imports.push(self.parse_import()?);
                continue;
            }

            // Using
            if self.stream.at(TokenKind::KwUsing) {
                usings.push(self.parse_using()?);
                continue;
            }

            // Try type declaration or module field. The spec restricts
            // import.hx to imports/usings only, but practical usage in this
            // codebase (and the legacy nom parser) tolerates typedefs,
            // interfaces, and helper classes here. Parse them through
            // instead of erroring — being stricter than the existing
            // parser would just route every import.hx file through the
            // legacy fallback for no functional gain.
            if self.is_at_type_declaration() {
                match self.parse_type_declaration() {
                    Ok(decl) => declarations.push(decl),
                    Err(e) => {
                        self.errors.push(e);
                        self.synchronize();
                    }
                }
                continue;
            }

            // Module-level field (var, final, function with modifiers/metadata)
            if self.is_at_module_field() {
                match self.parse_module_field() {
                    Ok(field) => module_fields.push(field),
                    Err(e) => {
                        self.errors.push(e);
                        self.synchronize();
                    }
                }
                continue;
            }

            // Skip conditional compilation directives
            if self.stream.at(TokenKind::Hash) {
                self.skip_conditional_block();
                continue;
            }

            // Unknown token — skip
            if !self.stream.is_eof() {
                self.stream.advance();
            }
        }

        let span = Span::new(start, self.source.len());

        if !self.errors.is_empty() {
            return Err(self.errors.clone());
        }

        Ok(HaxeFile {
            filename: self.file_name.clone(),
            input: if debug {
                Some(self.source.to_string())
            } else {
                None
            },
            package,
            imports,
            using: usings,
            module_fields,
            declarations,
            span,
        })
    }

    /// Check if current position starts a type declaration.
    fn is_at_type_declaration(&self) -> bool {
        // Look past metadata and modifiers for a declaration keyword
        let mut i = 0;
        loop {
            let tok = self.stream.peek_at(i);
            match tok.kind {
                TokenKind::At | TokenKind::AtColon => {
                    // Skip metadata: @name or @:name(...)
                    i += 1;
                    // Skip metadata name
                    if self.stream.peek_at(i).kind == TokenKind::Ident
                        || self.stream.peek_at(i).kind.is_keyword()
                    {
                        i += 1;
                    }
                    while self.stream.peek_at(i).kind == TokenKind::Dot
                        && (self.stream.peek_at(i + 1).kind == TokenKind::Ident
                            || self.stream.peek_at(i + 1).kind.is_keyword())
                    {
                        i += 2;
                    }
                    // Skip params if present
                    if self.stream.peek_at(i).kind == TokenKind::LParen {
                        let mut depth = 1;
                        i += 1;
                        while depth > 0 {
                            match self.stream.peek_at(i).kind {
                                TokenKind::LParen => depth += 1,
                                TokenKind::RParen => depth -= 1,
                                TokenKind::Eof => return false,
                                _ => {}
                            }
                            i += 1;
                        }
                    }
                }
                TokenKind::KwPublic
                | TokenKind::KwPrivate
                | TokenKind::KwStatic
                | TokenKind::KwInline
                | TokenKind::KwExtern
                | TokenKind::KwFinal
                | TokenKind::KwOverride => {
                    i += 1;
                }
                TokenKind::KwClass
                | TokenKind::KwInterface
                | TokenKind::KwEnum
                | TokenKind::KwTypedef
                | TokenKind::KwAbstract => {
                    return true;
                }
                _ => return false,
            }
        }
    }

    /// Check if current position starts a module-level field.
    fn is_at_module_field(&self) -> bool {
        let mut i = 0;
        loop {
            let tok = self.stream.peek_at(i);
            match tok.kind {
                TokenKind::At | TokenKind::AtColon => {
                    i += 1;
                    if self.stream.peek_at(i).kind == TokenKind::Ident
                        || self.stream.peek_at(i).kind.is_keyword()
                    {
                        i += 1;
                    }
                    while self.stream.peek_at(i).kind == TokenKind::Dot
                        && (self.stream.peek_at(i + 1).kind == TokenKind::Ident
                            || self.stream.peek_at(i + 1).kind.is_keyword())
                    {
                        i += 2;
                    }
                    if self.stream.peek_at(i).kind == TokenKind::LParen {
                        let mut depth = 1;
                        i += 1;
                        while depth > 0 {
                            match self.stream.peek_at(i).kind {
                                TokenKind::LParen => depth += 1,
                                TokenKind::RParen => depth -= 1,
                                TokenKind::Eof => return false,
                                _ => {}
                            }
                            i += 1;
                        }
                    }
                }
                TokenKind::KwPublic
                | TokenKind::KwPrivate
                | TokenKind::KwStatic
                | TokenKind::KwInline
                | TokenKind::KwExtern
                | TokenKind::KwOverride
                | TokenKind::KwDynamic
                | TokenKind::KwMacro => {
                    i += 1;
                }
                // `overload` is an identifier used as a modifier.
                TokenKind::Ident if self.stream.text_at(i) == "overload" => {
                    i += 1;
                }
                TokenKind::KwFinal => {
                    // `final` can be a modifier (before var/function) or a
                    // standalone declaration (`final x: Int = 42`). If the
                    // next token is an identifier, it's a field declaration.
                    if self.stream.peek_at(i + 1).kind == TokenKind::Ident {
                        return true;
                    }
                    i += 1;
                }
                TokenKind::KwVar | TokenKind::KwFunction => return true,
                _ => return false,
            }
        }
    }

    /// Skip to next top-level declaration for error recovery.
    fn synchronize(&mut self) {
        loop {
            if self.stream.is_eof() {
                break;
            }
            match self.stream.peek().kind {
                TokenKind::KwClass
                | TokenKind::KwInterface
                | TokenKind::KwEnum
                | TokenKind::KwTypedef
                | TokenKind::KwAbstract
                | TokenKind::KwImport
                | TokenKind::KwUsing
                | TokenKind::KwPackage => break,
                TokenKind::RBrace => {
                    self.stream.advance();
                    break;
                }
                _ => {
                    self.stream.advance();
                }
            }
        }
    }

    /// Skip a conditional compilation block (#if ... #end)
    fn skip_conditional_block(&mut self) {
        self.stream.advance(); // skip #
        let mut depth = 1;
        while !self.stream.is_eof() && depth > 0 {
            let _text = self.stream.current_text();
            if self.stream.at(TokenKind::Hash) {
                self.stream.advance();
                let next = self.stream.current_text();
                if next == "if" {
                    depth += 1;
                    self.stream.advance();
                } else if next == "end" {
                    depth -= 1;
                    self.stream.advance();
                } else {
                    // #else, #elseif, etc.
                }
            } else {
                self.stream.advance();
            }
        }
    }

    // === Shared helpers ===

    /// Parse a dotted path: `a.b.c`
    pub(crate) fn parse_dotted_path(&mut self) -> Result<Vec<String>, ParseError> {
        let mut path = Vec::new();

        // First segment must be an identifier
        let text = self.stream.current_text().to_string();
        if !self.stream.at(TokenKind::Ident) && !self.stream.peek().kind.is_keyword() {
            return Err(ParseError::new(
                &format!("expected identifier, found '{}'", text),
                self.stream.peek().span,
            ));
        }
        path.push(text);
        self.stream.advance();

        // Additional segments separated by dots
        while self.stream.eat(TokenKind::Dot).is_some() {
            let text = self.stream.current_text().to_string();
            if self.stream.at(TokenKind::Ident) || self.stream.peek().kind.is_keyword() {
                path.push(text);
                self.stream.advance();
            } else if self.stream.at(TokenKind::Star) {
                path.push("*".to_string());
                self.stream.advance();
                break;
            } else {
                break;
            }
        }

        Ok(path)
    }

    /// Parse metadata list: `@meta @:native("name")` etc.
    pub(crate) fn parse_metadata_list(&mut self) -> Vec<Metadata> {
        self.parse_metadata_list_inner(false)
    }

    /// Metadata in EXPRESSION position, where `@:m (e)` is ambiguous: the
    /// parenthesised group is the metadata's parameter list only when it
    /// follows the name immediately. With whitespace between, it is the
    /// annotated expression -- otherwise `@:m (20 + 3)` eats its own operand
    /// and the parse dies on the token after it.
    ///
    /// Declarations do not have the ambiguity (no expression follows), so they
    /// keep accepting `@:native ("x")`.
    pub(crate) fn parse_metadata_list_expr(&mut self) -> Vec<Metadata> {
        self.parse_metadata_list_inner(true)
    }

    fn parse_metadata_list_inner(&mut self, params_must_be_adjacent: bool) -> Vec<Metadata> {
        let mut metas = Vec::new();
        while self.stream.at(TokenKind::At) || self.stream.at(TokenKind::AtColon) {
            if let Ok(meta) = self.parse_metadata(params_must_be_adjacent) {
                metas.push(meta);
            } else {
                break;
            }
        }
        metas
    }

    fn parse_metadata(&mut self, params_must_be_adjacent: bool) -> Result<Metadata, ParseError> {
        let start = self.stream.current_offset();
        let compile_time = self.stream.at(TokenKind::AtColon);

        self.stream.advance(); // skip @ or @:

        // Name (can be keyword like "native", "forward", etc.) and may be
        // dotted for namespaced metadata: `@:haxe.warning("-WGenerator")`.
        let mut name = self.stream.current_text().to_string();
        let mut name_end = self.stream.peek().span.end;
        self.stream.advance();
        while self.stream.at(TokenKind::Dot)
            && (self.stream.peek_at(1).kind == TokenKind::Ident
                || self.stream.peek_at(1).kind.is_keyword())
        {
            self.stream.advance(); // skip .
            name.push('.');
            name.push_str(self.stream.current_text());
            name_end = self.stream.peek().span.end;
            self.stream.advance();
        }

        // Optional parameters
        let params_adjacent = self.stream.peek().span.start == name_end;
        let params =
            if self.stream.at(TokenKind::LParen) && (!params_must_be_adjacent || params_adjacent) {
                self.stream.advance(); // skip (
                let mut args = Vec::new();
                while !self.stream.at(TokenKind::RParen) && !self.stream.is_eof() {
                    match self.parse_expression() {
                        Ok(expr) => args.push(expr),
                        Err(_) => {
                            // Skip to closing paren
                            while !self.stream.at(TokenKind::RParen) && !self.stream.is_eof() {
                                self.stream.advance();
                            }
                            break;
                        }
                    }
                    if !self.stream.at(TokenKind::RParen) {
                        self.stream.eat(TokenKind::Comma);
                    }
                }
                self.stream.eat(TokenKind::RParen);
                args
            } else {
                Vec::new()
            };

        let span = self.stream.span_from(start);

        Ok(Metadata {
            name,
            params,
            span,
            compile_time,
        })
    }

    /// Parse access and modifiers: `public static inline`
    pub(crate) fn parse_access_and_modifiers(&mut self) -> (Option<Access>, Vec<Modifier>) {
        let mut access = None;
        let mut modifiers = Vec::new();

        loop {
            match self.stream.peek().kind {
                TokenKind::KwPublic => {
                    access = Some(Access::Public);
                    self.stream.advance();
                }
                TokenKind::KwPrivate => {
                    access = Some(Access::Private);
                    self.stream.advance();
                }
                TokenKind::KwStatic => {
                    modifiers.push(Modifier::Static);
                    self.stream.advance();
                }
                TokenKind::KwInline => {
                    modifiers.push(Modifier::Inline);
                    self.stream.advance();
                }
                TokenKind::KwOverride => {
                    modifiers.push(Modifier::Override);
                    self.stream.advance();
                }
                TokenKind::KwExtern => {
                    modifiers.push(Modifier::Extern);
                    self.stream.advance();
                }
                TokenKind::KwFinal => {
                    modifiers.push(Modifier::Final);
                    self.stream.advance();
                }
                TokenKind::KwDynamic => {
                    modifiers.push(Modifier::Dynamic);
                    self.stream.advance();
                }
                TokenKind::KwMacro => {
                    modifiers.push(Modifier::Macro);
                    self.stream.advance();
                }
                _ => break,
            }
        }

        (access, modifiers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dotted_metadata_survives_declaration_lookahead() {
        let file = rd_parse(
            "@:forward.new abstract Wrapper<T>(T) {}\n@:custom.namespace(1) macro function build() return macro 1;",
            "test.hx",
            false,
            false,
        )
        .unwrap();
        let TypeDeclaration::Abstract(wrapper) = &file.declarations[0] else {
            panic!("expected abstract declaration");
        };
        assert_eq!(wrapper.meta[0].name, "forward.new");
        assert_eq!(file.module_fields[0].meta[0].name, "custom.namespace");
        assert_eq!(file.module_fields[0].meta[0].params.len(), 1);
        assert!(file.module_fields[0].modifiers.contains(&Modifier::Macro));
    }

    #[test]
    fn test_parse_empty_file() {
        let result = rd_parse("", "test.hx", false, false);
        assert!(result.is_ok());
        let file = result.unwrap();
        assert!(file.declarations.is_empty());
    }

    #[test]
    fn test_parse_package() {
        let result = rd_parse("package com.example;", "test.hx", false, false);
        assert!(result.is_ok());
        let file = result.unwrap();
        assert!(file.package.is_some());
        assert_eq!(file.package.unwrap().path, vec!["com", "example"]);
    }

    #[test]
    fn test_parse_root_package() {
        for source in ["package;\nclass A {}", "package ;\nclass A {}"] {
            let file = rd_parse(source, "test.hx", false, false).unwrap();
            assert!(file.package.is_none(), "{source}");
            assert_eq!(file.declarations.len(), 1, "{source}");
        }
    }

    #[test]
    fn a_switch_subject_may_continue_after_its_parentheses() {
        for source in [
            "class A { function f(s:String) { switch (s:String).substring(0, 6) { case 'a': 1; default: 2; } } }",
            "class A { function f(a:Array<Int>) { switch (untyped a.x)[0] { case 1: 1; default: 2; } } }",
            "class A { function f(a:Int) { switch (a) { case 1: 1; default: 2; } } }",
            "class A { function f(a:Int) { switch a { case 1: 1; default: 2; } } }",
        ] {
            let file = rd_parse(source, "test.hx", false, false)
                .unwrap_or_else(|e| panic!("{source}: {e:?}"));
            assert_eq!(file.declarations.len(), 1, "{source}");
        }
    }

    #[test]
    fn a_default_may_come_before_a_case() {
        let source = "class A { function f(s:Int) { switch s { default: case 1: trace(1); case 2: trace(2); } } }";
        let file = rd_parse(source, "test.hx", false, false).unwrap();
        let TypeDeclaration::Class(class) = &file.declarations[0] else {
            panic!("class")
        };
        let ClassFieldKind::Function(function) = &class.fields[0].kind else {
            panic!("method")
        };
        let text = format!("{:?}", function.body);
        assert!(text.contains("Switch"), "{text}");
        assert_eq!(text.matches("patterns").count(), 2, "{text}");
    }

    #[test]
    fn a_class_takes_implements_before_extends() {
        let file = rd_parse(
            "class A implements I, J extends B {}",
            "test.hx",
            false,
            false,
        )
        .unwrap();
        let TypeDeclaration::Class(class) = &file.declarations[0] else {
            panic!("class")
        };
        assert!(class.extends.is_some());
        assert_eq!(class.implements.len(), 2);
    }

    #[test]
    fn an_object_literal_may_key_on_a_splice() {
        let file = rd_parse(
            "class A { function f() { return macro { $key : 1, other: 2 }; } }",
            "test.hx",
            false,
            false,
        )
        .unwrap();
        assert_eq!(file.declarations.len(), 1);
    }

    #[test]
    fn test_parse_import() {
        let result = rd_parse("import haxe.ds.StringMap;", "test.hx", false, false);
        assert!(result.is_ok());
        let file = result.unwrap();
        assert_eq!(file.imports.len(), 1);
        assert_eq!(file.imports[0].path, vec!["haxe", "ds", "StringMap"]);
    }

    #[test]
    fn test_parse_empty_class() {
        let result = rd_parse("class Foo {}", "test.hx", false, false);
        assert!(result.is_ok());
        let file = result.unwrap();
        assert_eq!(file.declarations.len(), 1);
        if let TypeDeclaration::Class(c) = &file.declarations[0] {
            assert_eq!(c.name, "Foo");
            assert!(c.fields.is_empty());
        } else {
            panic!("expected class declaration");
        }
    }

    #[test]
    fn test_parse_class_with_extends() {
        let result = rd_parse(
            "class Bar extends Foo implements IBaz {}",
            "test.hx",
            false,
            false,
        );
        assert!(result.is_ok());
        let file = result.unwrap();
        if let TypeDeclaration::Class(c) = &file.declarations[0] {
            assert_eq!(c.name, "Bar");
            assert!(c.extends.is_some());
            assert_eq!(c.implements.len(), 1);
        } else {
            panic!("expected class declaration");
        }
    }

    #[test]
    fn test_parse_enum() {
        let result = rd_parse("enum Color { Red; Green; Blue; }", "test.hx", false, false);
        assert!(result.is_ok());
        let file = result.unwrap();
        if let TypeDeclaration::Enum(e) = &file.declarations[0] {
            assert_eq!(e.name, "Color");
            assert_eq!(e.constructors.len(), 3);
        } else {
            panic!("expected enum declaration");
        }
    }
}

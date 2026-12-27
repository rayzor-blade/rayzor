//! Disposable editor inference using import signatures instead of their bodies.

use super::*;

impl CompilationUnit {
    /// Preview graphs contain incomplete imports and must never enter BLADE.
    pub fn new_editor_preview(mut config: CompilationConfig) -> Self {
        config.typecheck_only = true;
        config.record_references = true;
        config.continue_after_macro_errors = true;
        config.enable_cache = false;
        config.profile_typecheck = false;
        config.pipeline_config.enable_macro_expansion = false;
        let mut unit = Self::new(config);
        unit.editor_preview = true;
        unit
    }

    /// How an import that is not one of the unit's own files is reduced before
    /// it is lowered, if it is. The view says whether it dropped anything.
    pub(super) fn import_view(&self, filename: &str) -> Option<fn(&mut parser::HaxeFile) -> bool> {
        if self
            .completed_imports
            .contains(&source_file_identity(filename))
        {
            return None;
        }
        if self.editor_preview {
            return Some(signatures);
        }
        let path = Path::new(filename);
        (self.config.import_declarations
            && !self
                .config
                .stdlib_paths
                .iter()
                .any(|stdlib| path.starts_with(stdlib)))
        .then_some(declarations)
    }
}

fn simple(expr: &parser::Expr) -> bool {
    use parser::ExprKind::*;
    match &expr.kind {
        Int(_) | Float(_) | String(_) | Bool(_) | Null | Ident(_) | This => true,
        Field { expr, .. } | Paren(expr) | TypeCheck { expr, .. } => simple(expr),
        Array(values) | Tuple(values) => values.len() <= 32 && values.iter().all(simple),
        Object(fields) => fields.len() <= 32 && fields.iter().all(|field| simple(&field.expr)),
        Call { expr, args } => simple(expr) && args.len() <= 32 && args.iter().all(simple),
        New { args, .. } => args.len() <= 32 && args.iter().all(simple),
        _ => false,
    }
}

pub(super) fn signatures(file: &mut parser::HaxeFile) -> bool {
    fn dynamic(span: parser::Span) -> parser::Type {
        parser::Type::Path {
            path: parser::TypePath {
                package: Vec::new(),
                name: "Dynamic".into(),
                sub: None,
            },
            params: Vec::new(),
            span,
        }
    }
    fn function(function: &mut parser::Function) {
        function.body = None;
        if function.name != "new" && function.return_type.is_none() {
            function.return_type = Some(parser::Type::Path {
                path: parser::TypePath {
                    package: Vec::new(),
                    name: "Dynamic".into(),
                    sub: None,
                },
                params: Vec::new(),
                span: function.span,
            });
        }
    }
    for declaration in &mut file.declarations {
        let fields = match declaration {
            parser::TypeDeclaration::Class(class) => {
                class.meta.retain(|meta| {
                    !matches!(
                        meta.name.trim_start_matches(':'),
                        "build" | "autoBuild" | "genericBuild"
                    )
                });
                &mut class.fields
            }
            parser::TypeDeclaration::Interface(class) => &mut class.fields,
            parser::TypeDeclaration::Abstract(class) => &mut class.fields,
            _ => continue,
        };
        for field in fields {
            match &mut field.kind {
                parser::ClassFieldKind::Function(method) => function(method),
                parser::ClassFieldKind::Var {
                    type_hint, expr, ..
                }
                | parser::ClassFieldKind::Final {
                    type_hint, expr, ..
                }
                | parser::ClassFieldKind::Property {
                    type_hint, expr, ..
                } => {
                    if type_hint.is_some() {
                        *expr = None;
                    } else if expr.as_ref().is_some_and(|expr| !simple(expr)) {
                        *type_hint = Some(dynamic(field.span));
                        *expr = None;
                    }
                }
            }
        }
    }
    for field in &mut file.module_fields {
        if let parser::ModuleFieldKind::Function(method) = &mut field.kind {
            function(method);
        }
    }
    prune_imports(file);
    true
}

/// Drops the imports that nothing left in `file` names.
fn prune_imports(file: &mut parser::HaxeFile) {
    let imports = std::mem::take(&mut file.imports);
    let uses = CompilationUnit::extract_all_dependencies(file);
    file.imports = imports
        .into_iter()
        .filter(|import| {
            let short = match &import.mode {
                parser::ImportMode::Alias(alias) => Some(alias.as_str()),
                _ => import.path.last().map(String::as_str),
            };
            matches!(
                import.mode,
                parser::ImportMode::Wildcard | parser::ImportMode::WildcardWithExclusions(_)
            ) || uses.iter().any(|name| {
                let name = name.strip_prefix("new:").unwrap_or(name);
                short.is_some_and(|short| name == short || name.starts_with(&format!("{short}.")))
                    || name == import.path.join(".")
            })
        })
        .collect();
}

/// Reduces an import to what editor analysis reads of it. A method with a
/// declared return type and typed parameters loses its body, as does a typed
/// variable's non-trivial initializer; whatever only those bodies named then
/// goes unloaded. A class a macro builds or defines keeps everything, because
/// macros read bodies, and so does any member whose type is inferred from its
/// body. Returns whether anything was dropped.
pub(super) fn declarations(file: &mut parser::HaxeFile) -> bool {
    fn function(function: &mut parser::Function, modifiers: &[parser::Modifier]) -> bool {
        // A parameter with neither a type nor a default is typed by the body.
        let declared = (function.return_type.is_some() || function.name == "new")
            && function
                .params
                .iter()
                .all(|param| param.type_hint.is_some() || param.default_value.is_some());
        let inline = modifiers.contains(&parser::Modifier::Inline);
        if function.body.is_none() || !declared || inline {
            return false;
        }
        function.body = None;
        true
    }
    let mut macro_class = false;
    let mut stripped = false;
    for declaration in &mut file.declarations {
        let (meta, fields, value_type) = match declaration {
            parser::TypeDeclaration::Class(class) => (&class.meta, &mut class.fields, false),
            parser::TypeDeclaration::Abstract(class) => (&class.meta, &mut class.fields, true),
            parser::TypeDeclaration::Interface(_)
            | parser::TypeDeclaration::Enum(_)
            | parser::TypeDeclaration::Typedef(_) => continue,
            parser::TypeDeclaration::Conditional(_) => {
                macro_class = true;
                continue;
            }
        };
        if meta.iter().any(|meta| {
            matches!(
                meta.name.trim_start_matches(':'),
                "build" | "autoBuild" | "genericBuild" | "generic" | "const"
            )
        }) || fields
            .iter()
            .any(|field| field.modifiers.contains(&parser::Modifier::Macro))
        {
            macro_class = true;
            continue;
        }
        for field in fields {
            match &mut field.kind {
                parser::ClassFieldKind::Function(method) => {
                    stripped |= function(method, &field.modifiers);
                }
                parser::ClassFieldKind::Var {
                    type_hint, expr, ..
                }
                | parser::ClassFieldKind::Final {
                    type_hint, expr, ..
                }
                | parser::ClassFieldKind::Property {
                    type_hint, expr, ..
                } => {
                    if !value_type
                        && type_hint.is_some()
                        && !field.modifiers.contains(&parser::Modifier::Inline)
                        && expr.as_ref().is_some_and(|expr| !simple(expr))
                    {
                        *expr = None;
                        stripped = true;
                    }
                }
            }
        }
    }
    for field in &mut file.module_fields {
        if let parser::ModuleFieldKind::Function(method) = &mut field.kind {
            stripped |= function(method, &field.modifiers);
        }
    }
    if stripped && !macro_class {
        prune_imports(file);
    }
    stripped
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reduced(source: &str) -> parser::HaxeFile {
        let mut file = parser::parse_haxe_file("Probe.hx", source, false).expect("parses");
        declarations(&mut file);
        file
    }

    fn class_fields(file: &parser::HaxeFile) -> &[parser::ClassField] {
        match &file.declarations[0] {
            parser::TypeDeclaration::Class(class) => &class.fields,
            _ => panic!("a class"),
        }
    }

    fn body_of<'a>(
        fields: &'a [parser::ClassField],
        name: &str,
    ) -> &'a Option<std::sync::Arc<parser::Expr>> {
        fields
            .iter()
            .find_map(|field| match &field.kind {
                parser::ClassFieldKind::Function(function) if function.name == name => {
                    Some(&function.body)
                }
                _ => None,
            })
            .expect("method")
    }

    #[test]
    fn declared_methods_lose_their_bodies_and_inferred_ones_keep_them() {
        let file = reduced(
            "package p;\nimport q.Used;\nimport q.Unused;\nclass A {\n\
             public function new() { var u = new Used(); }\n\
             public function typed():Int { return new Unused().n; }\n\
             public function inferred() { return 1; }\n\
             public inline function twice():Int { return 2; }\n}",
        );
        let fields = class_fields(&file);
        assert!(body_of(fields, "new").is_none());
        assert!(body_of(fields, "typed").is_none());
        assert!(body_of(fields, "inferred").is_some());
        assert!(body_of(fields, "twice").is_some());
        assert!(
            file.imports.is_empty(),
            "imports named only by stripped bodies go"
        );
    }

    #[test]
    fn a_function_with_an_untyped_parameter_keeps_its_body() {
        let file = reduced(
            "class A {\n public function new(items, name = \"\") { this.items = items; }\n\
             public function typed(x:Int, y = 2):Int { return x + y; }\n\
             public function open(x):Int { return x; }\n}",
        );
        let fields = class_fields(&file);
        assert!(body_of(fields, "new").is_some());
        assert!(body_of(fields, "typed").is_none());
        assert!(body_of(fields, "open").is_some());
    }

    #[test]
    fn typed_variables_lose_non_trivial_initializers_only() {
        let file = reduced(
            "class A {\n static var big:Array<Int> = [for (i in 0...10) i];\n\
             static var small:Int = 3;\n static var open = [for (i in 0...10) i];\n}",
        );
        let initial = |name: &str| {
            class_fields(&file)
                .iter()
                .find_map(|field| match &field.kind {
                    parser::ClassFieldKind::Var { name: n, expr, .. } if n == name => {
                        Some(expr.is_some())
                    }
                    _ => None,
                })
                .expect("field")
        };
        assert!(!initial("big"));
        assert!(initial("small"));
        assert!(initial("open"));
    }

    #[test]
    fn it_says_whether_it_dropped_anything() {
        let parse = |source: &str| parser::parse_haxe_file("Probe.hx", source, false).unwrap();
        let body = "public function typed():Int { return 1; }";
        assert!(declarations(&mut parse(&format!("class A {{ {body} }}"))));
        assert!(!declarations(&mut parse(&format!(
            "@:build(m.B.build())\nclass A {{ {body} }}"
        ))));
        assert!(!declarations(&mut parse(
            "class A { public function inferred() { return 1; } }"
        )));
    }

    #[test]
    fn classes_macros_read_stay_whole() {
        let file = reduced(
            "import q.Used;\n@:build(m.B.build())\nclass A {\n\
             public function typed():Int { return new Used().n; }\n}",
        );
        assert!(body_of(class_fields(&file), "typed").is_some());
        assert_eq!(file.imports.len(), 1);
        let file = reduced(
            "class B {\n macro public static function m():Int { return 1; }\n\
             public function typed():Int { return 2; }\n}",
        );
        assert!(body_of(class_fields(&file), "typed").is_some());
    }
}

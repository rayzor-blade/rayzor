//! Imports the editor read without their bodies, read whole once a macro of
//! the open file may have needed what those bodies register.

use super::macro_names::{each_body, each_expr, path_of};
use super::*;
use std::collections::VecDeque;

impl CompilationUnit {
    /// Whether a macro of `file`'s own failed to expand.
    pub(crate) fn macro_failed_in(&self, filename: &str) -> bool {
        self.file_macro_diagnostics
            .get(&source_file_identity(filename))
            .is_some_and(|found| {
                found.iter().any(|found| {
                    matches!(found.severity, crate::macro_system::MacroSeverity::Error)
                })
            })
    }

    /// Whether the macro function `class.method`, named by a call in `file`,
    /// is declared in a module `file` can reach by that name.
    fn declares_macro(&self, file: &parser::HaxeFile, path: &[&str]) -> bool {
        let Some((method, owner)) = path.split_last() else {
            return false;
        };
        let Some(class) = owner.last() else {
            return false;
        };
        let mut modules = vec![owner.join(".")];
        if owner.len() == 1 {
            let package = file
                .package
                .as_ref()
                .map(|package| package.path.join("."))
                .filter(|package| !package.is_empty());
            modules.extend(package.map(|package| format!("{package}.{class}")));
            for import in &file.imports {
                let whole = import.path.join(".");
                match &import.mode {
                    parser::ImportMode::Alias(alias) if alias == class => modules.push(whole),
                    parser::ImportMode::Wildcard
                    | parser::ImportMode::WildcardWithExclusions(_) => {
                        modules.push(format!("{whole}.{class}"))
                    }
                    _ if import.path.last().map(String::as_str) == Some(class) => {
                        modules.push(whole)
                    }
                    _ => {}
                }
            }
        }
        modules.iter().any(|module| {
            let Some(path) = self
                .namespace_resolver
                .resolve_qualified_path_to_file_force(module)
            else {
                return false;
            };
            let Ok(source) = self.read_source(&path) else {
                return false;
            };
            if !source.contains("macro") {
                return false;
            }
            let name = path.to_string_lossy();
            let Ok(declared) = parser::haxe_parser::parse_haxe_file_with_config(
                &name,
                &source,
                true,
                true,
                &self.preprocessor_config_for(&name),
            ) else {
                return false;
            };
            declared.declarations.iter().any(|declaration| {
                let parser::TypeDeclaration::Class(declared) = declaration else {
                    return false;
                };
                declared.name == *class
                    && declared.fields.iter().any(|field| {
                        field.modifiers.contains(&parser::Modifier::Macro)
                            && matches!(&field.kind, parser::ClassFieldKind::Function(function)
                                if function.name == *method)
                    })
            })
        })
    }

    /// Whether a function body or an initializer of `file` calls a macro.
    fn calls_a_macro(&self, file: &parser::HaxeFile) -> bool {
        let mut calls = BTreeSet::new();
        each_body(file, &mut |body| {
            each_expr(body, false, &mut |expr, quoted| {
                if let parser::ExprKind::Call { expr: callee, .. } = &expr.kind
                    && !quoted
                    && let Some(path) = path_of(callee)
                    && path.len() > 1
                {
                    calls.insert(path.iter().map(|name| name.to_string()).collect::<Vec<_>>());
                }
            })
        });
        calls.iter().any(|call| {
            let call: Vec<&str> = call.iter().map(String::as_str).collect();
            self.declares_macro(file, &call)
        })
    }

    /// The module a name stands for, when it is one of the project's: not the
    /// standard library, not one of the unit's own files.
    fn project_module(&self, name: &str) -> Option<PathBuf> {
        let file = self
            .namespace_resolver
            .resolve_qualified_path_to_file_force(name)?;
        let identity = source_file_identity(&file.to_string_lossy());
        (!self.is_stdlib_source(&file.to_string_lossy())
            && !self
                .user_files
                .iter()
                .any(|user| source_file_identity(&user.filename) == identity))
        .then_some(identity)
    }

    /// Reads whole the modules that call a macro and that the editor left
    /// out: imports it read without their bodies, and the modules those
    /// bodies name that nothing loaded. Whether there were any.
    pub(crate) fn complete_imports_that_call_macros(&mut self) -> bool {
        if self.scanned_declarations == self.declaration_imports {
            return false;
        }
        let mut queue: VecDeque<(PathBuf, Option<String>)> = self
            .declaration_imports
            .iter()
            .map(|identity| (identity.clone(), None))
            .collect();
        let mut seen: BTreeSet<PathBuf> = self.declaration_imports.clone();
        // Imports to read again, and modules to load whole.
        let mut reread = Vec::new();
        let mut fetch: Vec<(PathBuf, String)> = Vec::new();
        let mut named = BTreeSet::new();
        while let Some((identity, unloaded)) = queue.pop_front() {
            let filename = identity.to_string_lossy().to_string();
            let Ok(source) = self.read_source(&identity) else {
                continue;
            };
            let Ok(file) = parser::haxe_parser::parse_haxe_file_with_config(
                &filename,
                &source,
                true,
                true,
                &self.preprocessor_config_for(&filename),
            ) else {
                continue;
            };
            let calls = self.calls_a_macro(&file);
            if calls {
                match unloaded {
                    Some(name) => fetch.push((identity.clone(), name)),
                    None => reread.push(identity.clone()),
                }
            }
            for name in Self::extract_all_dependencies(&file) {
                let name = name
                    .strip_prefix("new:")
                    .or_else(|| name.strip_prefix("ext:"))
                    .map(str::to_string)
                    .unwrap_or(name);
                let Some(module) = self.project_module(&name) else {
                    continue;
                };
                // What is loaded whole has loaded what its bodies name.
                let loaded = self.compiled_files.contains_key(&module)
                    || self.namespace_resolver.is_file_loaded(&module);
                if !loaded {
                    // A module that calls a macro needs what its bodies name loaded first.
                    if calls {
                        named.insert(name.clone());
                    }
                    if seen.insert(module.clone()) {
                        queue.push_back((module, Some(name)));
                    }
                }
            }
        }
        if reread.is_empty() && fetch.is_empty() {
            self.scanned_declarations = self.declaration_imports.clone();
            return false;
        }
        for identity in reread
            .iter()
            .chain(fetch.iter().map(|(identity, _)| identity))
        {
            self.declaration_imports.remove(identity);
            self.completed_imports.insert(identity.clone());
        }
        named.extend(fetch.into_iter().map(|(_, name)| name));
        let fetched: Vec<String> = named.into_iter().collect();
        if !fetched.is_empty()
            && let Err(error) = self.load_imports_efficiently(&fetched)
        {
            debug!("Loading the modules that call macros failed: {error}");
        }
        self.build_unbuilt_imports(&reread);
        true
    }

    /// Puts back what the first expansion of `filename` left in the macros'
    /// state, so that expanding it again is the first time.
    pub(crate) fn forget_expansion_of(&mut self, filename: &str) {
        let key = std::fs::canonicalize(filename)
            .map(|path| path.to_string_lossy().into_owned())
            .unwrap_or_else(|_| filename.to_string());
        if let Some((undo, redo)) = self.macro_state_by_file.remove(&key)
            && let Ok(mut statics) = self.macro_statics.lock()
        {
            for name in redo.keys() {
                match undo.get(name) {
                    Some(value) => {
                        statics.insert(name.clone(), value.clone());
                    }
                    // A container the expansion created is shared: the macros of
                    // other modules have filled it since.
                    None if statics.get(name).is_some_and(|value| {
                        matches!(
                            value,
                            crate::macro_system::MacroValue::Array(_)
                                | crate::macro_system::MacroValue::Map(_)
                                | crate::macro_system::MacroValue::Object(_)
                        )
                    }) => {}
                    None => {
                        statics.remove(name);
                    }
                }
            }
        }
        for hook in self.macro_hooks_by_file.remove(&key).unwrap_or_default() {
            if let Some(at) = self.macro_hooks.iter().position(|held| *held == hook) {
                self.macro_hooks.remove(at);
            }
        }
    }
}

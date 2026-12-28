//! The macros that the bodies of imports call, run ahead of the open file.
//! The editor reads imports without their bodies, so what those macros
//! register would otherwise be missing when a macro of the open file asks.

use super::macro_names::{each_body, each_expr, path_of};
use super::*;
use std::collections::VecDeque;

impl CompilationUnit {
    /// The `(class, method)` pairs of the macro functions that `module`
    /// declares, read once.
    fn declared_macros<'a>(
        &self,
        module: &str,
        cache: &'a mut BTreeMap<String, Vec<(String, String)>>,
    ) -> &'a [(String, String)] {
        cache.entry(module.to_string()).or_insert_with(|| {
            let Some(path) = self
                .namespace_resolver
                .resolve_qualified_path_to_file_force(module)
            else {
                return Vec::new();
            };
            let Ok(source) = self.read_source(&path) else {
                return Vec::new();
            };
            if !source.contains("macro") {
                return Vec::new();
            }
            let name = path.to_string_lossy();
            let Ok(declared) = parser::haxe_parser::parse_haxe_file_with_config(
                &name,
                &source,
                true,
                true,
                &self.preprocessor_config_for(&name),
            ) else {
                return Vec::new();
            };
            let mut found = Vec::new();
            for declaration in &declared.declarations {
                let parser::TypeDeclaration::Class(class) = declaration else {
                    continue;
                };
                for field in &class.fields {
                    if let parser::ClassFieldKind::Function(function) = &field.kind
                        && field.modifiers.contains(&parser::Modifier::Macro)
                    {
                        found.push((class.name.clone(), function.name.clone()));
                    }
                }
            }
            found
        })
    }

    /// The module that declares the macro function `class.method`, named by a
    /// call in `file`, among those `file` can reach by that name.
    fn macro_owner(
        &self,
        file: &parser::HaxeFile,
        path: &[&str],
        cache: &mut BTreeMap<String, Vec<(String, String)>>,
    ) -> Option<String> {
        let (method, owner) = path.split_last()?;
        let class = owner.last()?;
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
        modules.into_iter().find(|module| {
            self.declared_macros(module, cache)
                .iter()
                .any(|(declared, name)| declared == class && name == method)
        })
    }

    /// The modules that declare the macros which a function body or an
    /// initializer of `file` calls.
    fn macro_owners(
        &self,
        file: &parser::HaxeFile,
        cache: &mut BTreeMap<String, Vec<(String, String)>>,
    ) -> BTreeSet<String> {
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
        calls
            .iter()
            .filter_map(|call| {
                let call: Vec<&str> = call.iter().map(String::as_str).collect();
                self.macro_owner(file, &call, cache)
            })
            .collect()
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

    /// Runs the macros that the bodies of imports call: the imports the editor
    /// read without bodies, and the modules those bodies name that nothing
    /// loaded. A module is expanded and no further, so the types stay as the
    /// editor read them and only what its macros register is added.
    pub(crate) fn expand_dependency_macros(&mut self) {
        if self.scanned_declarations == self.declaration_imports {
            return;
        }
        let mut queue: VecDeque<PathBuf> = self
            .declaration_imports
            .iter()
            .filter(|identity| !self.scanned_modules.contains(*identity))
            .cloned()
            .collect();
        let mut calling = Vec::new();
        let mut owners = BTreeSet::new();
        let mut declared = BTreeMap::new();
        let mut named: BTreeMap<String, Option<PathBuf>> = BTreeMap::new();
        let scope = crate::macro_system::profile::enter("driver: scan for body macros");
        while let Some(identity) = queue.pop_front() {
            if !self.scanned_modules.insert(identity.clone()) {
                continue;
            }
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
            for name in Self::extract_all_dependencies(&file) {
                let name = name
                    .strip_prefix("new:")
                    .or_else(|| name.strip_prefix("ext:"))
                    .map(str::to_string)
                    .unwrap_or(name);
                // The unloaded project module a name stands for, if it is one.
                let unloaded = named
                    .entry(name.clone())
                    .or_insert_with(|| {
                        let module = self.project_module(&name)?;
                        // What is loaded whole has loaded what its bodies name.
                        let loaded = self.compiled_files.contains_key(&module)
                            || self.namespace_resolver.is_file_loaded(&module);
                        (!loaded).then_some(module)
                    })
                    .clone();
                if let Some(module) = unloaded {
                    queue.push_back(module);
                }
            }
            let called = self.macro_owners(&file, &mut declared);
            if !called.is_empty() {
                owners.extend(called);
                calling.push((filename, source, file));
            }
        }
        drop(scope);
        self.scanned_declarations = self.declaration_imports.clone();
        if calling.is_empty() {
            return;
        }
        // The macros run only if what declares them is loaded.
        let owners: Vec<String> = owners.into_iter().collect();
        let scope = crate::macro_system::profile::enter("driver: load modules that declare macros");
        if let Err(error) = self.load_imports_efficiently(&owners) {
            debug!("Loading the modules that declare macros failed: {error}");
        }
        drop(scope);
        let scope = crate::macro_system::profile::enter("driver: expand body macros");
        self.expand_only = true;
        for (filename, source, file) in &calling {
            let _ = self.compile_ast_with_shared_state(filename, source, file, false, true, false);
        }
        self.expand_only = false;
        drop(scope);
    }
}

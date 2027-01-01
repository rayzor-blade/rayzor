// A module that needs a cyclic module, and is not in the cycle itself, lowers
// after its dependencies and before the modules that use it.
class Main {
	static function main() {
		Use.run();
	}
}

// A loop over an imported abstract uses the `iterator` that it forwards.
class Main {
	static function main() {
		var view = new View<String>(["a", "b"]), seen = "";
		for (value in view)
			seen += value;
		if (seen != "ab")
			throw seen;
		Sys.println("CONFORMANCE_OK");
	}
}

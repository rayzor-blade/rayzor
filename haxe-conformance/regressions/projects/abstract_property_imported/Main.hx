import Views;

// A property of an imported abstract goes through its accessors, whatever the
// abstract wraps, and wins over a built-in property of the same name.
class Main {
	static function check(what:String, got:String, want:String) {
		if (got != want)
			throw what + ": " + got + ", not " + want;
	}

	static function main() {
		var text = new Text("ab");
		check("text", text.upper + " " + text.length, "AB 20");

		var items = new Items([7, 8]);
		check("items", items.first + " " + items.length, "7 20");
		items.first = 5;
		items.first += 2;
		items.first++;
		check("items set", items.first + " " + items.ends(), "8 16");

		var pair = new Pair<String, Int>("rice", 4);
		check("pair", pair.a + " " + pair.b, "rice 4");
		var n:Int = pair.b + 1;
		check("pair value", pair.a.length + " " + n, "4 5");
		check("built-in", [1, 2, 3].length + " " + "abc".length, "3 3");
		Sys.println("CONFORMANCE_OK");
	}
}

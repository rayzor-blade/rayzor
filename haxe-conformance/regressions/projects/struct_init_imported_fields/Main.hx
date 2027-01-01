// A literal for a @:structInit class of another module stores each field with
// the field's own type, and an omitted field takes its literal initializer.
@:structInit
private class Local {
	public var id:Int;
	public var list:Array<Int> = null;
}

class Main {
	static function same(what:String, got:String, want:String) {
		if (got != want)
			throw what + ": " + got + ", not " + want;
	}

	static function text(r:Record):String
		return r.id + " " + r.level + " " + r.count + " " + r.ratio + " " + r.on + " " + r.name + " " + r.plain + " " + r.n + " " + r.f + " " + r.b + " "
			+ r.s;

	static function main() {
		var omitted:Record = {id: 1, plain: 1};
		same("omitted", text(omitted), "1 -3 100 2.5 true none 1 null null null null");
		if (omitted.n != null || omitted.f != null || omitted.b != null || omitted.list != null)
			throw "an omitted nullable field is not null";

		var nulls:Record = {id: 2, plain: 1.5, n: null, f: null, b: null, s: null, list: null};
		same("nulls", text(nulls), "2 -3 100 2.5 true none 1.5 null null null null");
		if (nulls.n != null || nulls.f != null || nulls.b != null || nulls.list != null)
			throw "a null field is not null";

		var given:Record = {id: 3, level: 0, count: 4, ratio: 5, on: false, name: "x", plain: 6, n: 0, f: 7, b: true, s: "y", list: [8]};
		same("given", text(given), "3 0 4 5 false x 6 0 7 true y");
		if (given.n != 0 || given.f != 7 || given.b != true || given.ratio + given.plain != 11 || given.list.length != 1 || given.list[0] != 8)
			throw "a given field lost its value";

		var local:Local = {id: 9};
		if (local.list != null)
			throw "an omitted array initialized to null is not null";
		Sys.println("CONFORMANCE_OK");
	}
}

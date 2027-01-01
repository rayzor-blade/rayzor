// A generic constructor called with a type parameter of its caller specializes
// for the type the caller is specialized for: from a generic class, and from
// an abstract declared here or imported, whose constructor is expanded.
private class LocalHolder<T> {
	public final items:Unique<T>;

	public function new(?values:Iterable<T>) {
		items = new Unique<T>(values);
	}
}

@:forward(length, add, has)
private abstract LocalSet<T>(Unique<T>) {
	public inline function new(?values:Iterable<T>) {
		this = new Unique<T>(values);
	}
}

class Main {
	// Equal to a literal only by its characters.
	static function made(text:String):String {
		var out = new StringBuf();
		for (i in 0...text.length)
			out.addChar(text.charCodeAt(i));
		return out.toString();
	}

	static function check(what:String, ok:Bool) {
		if (!ok)
			throw what;
	}

	static function main() {
		var holder = new Holder<String>(["rice", "salt"]);
		check("holder adds a duplicate", !holder.items.add(made("salt")));
		check("holder", holder.items.add("oil") && holder.items.has(made("oil")) && holder.items.length == 3);

		var local = new LocalHolder<String>(["rice"]);
		check("local holder", !local.items.add(made("rice")) && local.items.length == 1);

		var set = new UniqueSet<String>(["rice", "salt"]);
		check("set", !set.add(made("rice")) && set.add("oil") && set.length == 3);

		var localSet = new LocalSet<String>(["rice"]);
		check("local set", !localSet.add(made("rice")) && localSet.length == 1);

		var numbers = new UniqueSet<Int>([3, 4, 3]);
		check("ints", numbers.length == 2 && numbers.has(4) && !numbers.has(5));
		var floats = new LocalSet<Float>([1.5, 2.5]);
		check("floats", floats.has(2.5) && !floats.add(1.5) && !floats.has(2));
		Sys.println("CONFORMANCE_OK");
	}
}

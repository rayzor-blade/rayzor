// The JSON printer reads every shape a Dynamic Int or Float arrives in: on its
// own, as an array element, as a structure field and as a class field.
class JsonStringifyScalarsPoint {
	public var x:Float = 2.0;

	public function new() {}
}

class JsonStringifyScalars {
	static function check(value:Dynamic, expected:String) {
		var got = haxe.Json.stringify(value);
		if (got != expected)
			throw 'expected $expected, got $got';
	}

	static function main() {
		check(-7, "-7");
		check(1.5, "1.5");
		check(2.0, "2");
		check(Math.NaN, "null");
		check([1, 2], "[1,2]");
		check([1.5, 2.0], "[1.5,2]");
		check([true, false], "[true,false]");
		check({m: 1}, '{"m":1}');
		check({m: [2.5]}, '{"m":[2.5]}');
		var mixed:Array<Dynamic> = [1, 2.5, true, "s", null, [3], {z: 4}];
		check(mixed, '[1,2.5,true,"s",null,[3],{"z":4}]');
		var nullable:Array<Null<Int>> = [1, null, 0];
		check(nullable, "[1,null,0]");
		var pushed = new Array<Float>();
		pushed.push(3.25);
		pushed.push(4);
		check(pushed, "[3.25,4]");
		check(new JsonStringifyScalarsPoint(), '{"x":2}');
		var parsed:Dynamic = haxe.Json.parse('{"x":[1,2.5,true,null]}');
		parsed.x[0] = 11;
		check(parsed, '{"x":[11,2.5,true,null]}');
		Sys.println("CONFORMANCE_OK");
	}
}

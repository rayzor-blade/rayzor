abstract Text(String) {
	public var upper(get, never):String;
	public var length(get, never):Int;

	public inline function new(value:String)
		this = value;

	inline function get_upper():String
		return this.toUpperCase();

	function get_length():Int
		return this.length * 10;
}

abstract Items(Array<Int>) {
	public var first(get, set):Int;
	public var length(get, never):Int;

	public inline function new(values:Array<Int>)
		this = values;

	function get_first():Int
		return this[0];

	function set_first(value:Int):Int
		return this[0] = value;

	function get_length():Int
		return this.length * 10;

	public function ends():Int
		return first + this[this.length - 1];
}

abstract Pair<A, B>(Array<Dynamic>) {
	public var a(get, never):A;
	public var b(get, never):B;

	public inline function new(a:A, b:B)
		this = ([a, b] : Array<Dynamic>);

	inline function get_a():A
		return cast this[0];

	inline function get_b():B
		return cast this[1];
}

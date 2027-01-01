abstract Point({x:Int, y:Int}) {
	public var sum(get, never):Int;

	public inline function new(x:Int, y:Int)
		this = {x: x, y: y};

	function get_sum():Int
		return this.x + this.y;
}

class Plain {
	public static var reads = 0;

	public var value(get, never):Int;

	final held:Int;

	public function new(held:Int)
		this.held = held;

	function get_value():Int {
		reads++;
		return held;
	}
}

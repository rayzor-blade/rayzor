class Cell {
	public var held:Dynamic;

	public function new(held:Dynamic)
		this.held = held;

	public function read():Dynamic
		return held;
}

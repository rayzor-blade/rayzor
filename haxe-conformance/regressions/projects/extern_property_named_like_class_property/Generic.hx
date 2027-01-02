class Generic<T> {
	public static var writes = 0;

	public var value(get, set):T;

	final cell:Cell;

	public function new(value:T)
		cell = new Cell(value);

	inline function get_value():T
		return cell.read();

	inline function set_value(value:T):T {
		writes++;
		cell.held = value;
		return value;
	}
}

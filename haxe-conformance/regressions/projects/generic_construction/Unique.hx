class Unique<T> {
	final values:Array<T> = [];
	final equals:(T, T) -> Bool;

	public var length(get, never):Int;

	public function new(?initial:Iterable<T>, ?equals:(T, T) -> Bool) {
		this.equals = equals == null ? (a, b) -> a == b : equals;
		if (initial != null)
			for (value in initial)
				add(value);
	}

	function get_length():Int
		return values.length;

	public function add(value:T):Bool {
		if (has(value))
			return false;
		values.push(value);
		return true;
	}

	public function has(value:T):Bool {
		for (item in values)
			if (equals(item, value))
				return true;
		return false;
	}

	public function iterator():Iterator<T>
		return values.iterator();
}

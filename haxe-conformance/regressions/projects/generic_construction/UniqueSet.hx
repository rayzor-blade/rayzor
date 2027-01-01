@:forward(length, add, has, iterator)
abstract UniqueSet<T>(Unique<T>) {
	public inline function new(?values:Iterable<T>) {
		this = new Unique<T>(values);
	}
}

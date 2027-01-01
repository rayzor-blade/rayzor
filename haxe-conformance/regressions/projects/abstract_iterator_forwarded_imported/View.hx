@:forward(iterator)
abstract View<T>(Bag<T>) {
	public inline function new(values:Array<T>)
		this = new Bag<T>(values);
}

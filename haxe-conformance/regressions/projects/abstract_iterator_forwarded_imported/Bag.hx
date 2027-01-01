class Bag<T> {
	final values:Array<T>;

	public function new(values:Array<T>)
		this.values = values;

	public function iterator():Iterator<T>
		return values.iterator();
}

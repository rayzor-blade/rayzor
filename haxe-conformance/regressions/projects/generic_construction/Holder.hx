class Holder<T> {
	public final items:Unique<T>;

	public function new(?values:Iterable<T>) {
		items = new Unique<T>(values);
	}
}

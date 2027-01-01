class Reader {
	public static function read(input:haxe.io.BytesInput):Int {
		return input.readInt32();
	}
}

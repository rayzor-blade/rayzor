class Use {
	public static function run():Void {
		var made = Rec.read();
		if (made.line != 2 || made.text != "worse")
			throw "record: " + made.line;
		var number = Reader.read(new haxe.io.BytesInput(haxe.io.Bytes.ofHex("02000000")));
		if (number != 2)
			throw "reader: " + number;
		Sys.println("CONFORMANCE_OK");
	}
}

@:structInit class Rec {
	public var text:String;
	public var line:Int;

	public static function read():Rec {
		var help = pack.Help;
		var made:Rec = {text: "worse", line: 2};
		return made;
	}
}

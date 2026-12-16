class PartB {
	public static function describe():String {
		var id = new Id("n");
		var tag:Tag = "cde";
		return Id.PREFIX + id.next().value() + " " + tag.shout() + tag.length + " " + Id.twice(4);
	}
}

private abstract Id(String) {
	public static inline var PREFIX:String = "b";

	public inline function new(v:String)
		this = v;

	public inline function next():Id
		return new Id(this + "+");

	public inline function value():String
		return this;

	public static function twice(v:Int):String
		return "twice" + v;
}

@:forward(toLowerCase, length)
private abstract Tag(String) from String {
	public inline function shout():String
		return this.toLowerCase() + "?";
}

class PartA {
	public static function describe():String {
		var id = new Id(3);
		var tag:Tag = "ab";
		return Id.PREFIX + id.next().value() + " " + tag.shout() + tag.length + " " + Id.twice(4);
	}
}

private abstract Id(Int) {
	public static inline var PREFIX:String = "a";

	public inline function new(v:Int)
		this = v;

	public inline function next():Id
		return new Id(this + 1);

	public inline function value():Int
		return this;

	public static function twice(v:Int):Int
		return v * 2;
}

@:forward(toUpperCase, length)
private abstract Tag(String) from String {
	public inline function shout():String
		return this.toUpperCase() + "!";
}

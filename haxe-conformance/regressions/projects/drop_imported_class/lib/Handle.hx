package lib;

@:derive(Drop)
class Handle {
	public static var log:String = "";

	public var id:Int;

	public function new(id:Int)
		this.id = id;

	public function drop():Void
		log += "d" + id + ";";
}

class ReturnOnlyTypeParameter {
    static function pick<T>(value:Dynamic):T return value;
    static function absent<T>():T return null;

    var stored:Dynamic = "kept";
    public function new() {}
    function take<T>():T return stored;

    static function inReturn():String return pick("returned");

    static function main() {
        var number:Int = pick(41);
        var text:String = pick("hi");
        var items:Array<Int> = pick([1, 2]);
        var real:Float = pick(1.5);
        var record:{ var id:Int; } = { id: pick(7) };
        var maybe:Null<String> = absent();
        var held:String = new ReturnOnlyTypeParameter().take();
        var chosen:Int = if (number > 0) pick(5) else 0;
        var assigned:String;
        assigned = pick("assigned");
        if (number + 1 != 42) throw "int result";
        if (text.length != 2) throw "string result";
        if (items.length != 2) throw "array result";
        if (real * 2 != 3) throw "float result";
        if (record.id != 7) throw "field result";
        if (maybe != null) throw "null result";
        if (held != "kept") throw "method result";
        if (chosen != 5) throw "branch result";
        if (assigned != "assigned") throw "assignment result";
        if (inReturn() != "returned") throw "returned result";
        Sys.println("CONFORMANCE_OK");
    }
}

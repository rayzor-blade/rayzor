import haxe.io.*;

class Holder {
    var items = new Array<Int>();
    public function new() {}
    function add(n:Int) items.push(n);
}

class Filler extends Holder {
    public function run():Int {
        var before:Array<Int> = items;
        items = [];
        add(4);
        return before.length * 10 + items.length;
    }
}

class WildcardImportBuiltinNew {
    static function main() {
        var fresh = new Array<Int>();
        var same:Array<Int> = fresh;
        same.push(1);
        if (fresh.length != 1) throw "array built under a wildcard import";
        if (new Filler().run() != 1) throw "inferred field type under a wildcard import";
        var map = new Map<String, Int>();
        var named:Map<String, Int> = map;
        named.set("a", 2);
        if (map.get("a") != 2) throw "map built under a wildcard import";
        Sys.println("CONFORMANCE_OK");
    }
}

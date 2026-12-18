class MacroFunctionTypeParameters {
    static function main() {
        var subject = new Subject();
        var number:Int = subject.ident(3);
        var text:String = subject.ident("seen");
        if (number != 3 || text != "seen") throw "generated method type parameter";
        var table = new Map<String, Int>();
        table.set("n", 7);
        var found = subject.fetch(table);
        if (found.count != 7 || found.label != "seen") throw "generated local generic function";
        Sys.println("CONFORMANCE_OK");
    }
}

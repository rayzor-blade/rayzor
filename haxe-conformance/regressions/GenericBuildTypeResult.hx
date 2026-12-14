// A generic build may return the `Type` it looked up, not only a `ComplexType`.
#if !macro
@:genericBuild(GenericBuildTypeResult.target())
class Built<T> {}

class Target {
    public var n:Int;
    public function new(n:Int) {
        this.n = n;
    }
}
#end

class GenericBuildTypeResult {
    #if macro
    public static function target():haxe.macro.Type {
        return haxe.macro.Context.getType("Target");
    }
    #end

    #if !macro
    static function main() {
        var built = new Built<Int>(5);
        if (built.n != 5)
            throw "wrong value";
        Sys.println("CONFORMANCE_OK");
    }
    #end
}

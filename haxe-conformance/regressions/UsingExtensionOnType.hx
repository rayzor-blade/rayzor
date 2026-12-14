// A `using` extension applies to a `haxe.macro.Type` value in macro code.
#if macro
import haxe.macro.Context;
import haxe.macro.Expr;
import haxe.macro.Type;
using UsingExtensionOnType.TypeLabels;

class TypeLabels {
    public static function label(type:Type):String {
        return "<" + haxe.macro.TypeTools.toString(type) + ">";
    }
}
#end

class UsingExtensionOnType {
    public static macro function labelOf():haxe.macro.Expr {
        var type = haxe.macro.Context.getType("Int");
        return macro $v{type.label()};
    }

    #if !macro
    static function main() {
        if (labelOf() != "<Int>")
            throw "wrong label: " + labelOf();
        Sys.println("CONFORMANCE_OK");
    }
    #end
}

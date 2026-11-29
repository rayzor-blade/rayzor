// A tree nothing else can reach is released with its nodes; a node that is
// still named after the tree's last use must stay intact.
class Node {
    public var left:Node;
    public var right:Node;
    public var item:Int;

    public function new(left, right, item) {
        this.left = left;
        this.right = right;
        this.item = item;
    }

    public function check():Int {
        if (left == null) return item;
        return item + 2 * left.check() - right.check();
    }

    public function keepLeft():Void Main.held = left;

    public function graft(other:Node):Void left = other;
}

class Main {
    public static var held:Node;

    static function grow(item:Int, depth:Int):Node {
        if (depth > 0)
            return new Node(grow(item * 2 + 1, depth - 1), grow(item - 3, depth - 1), item);
        return new Node(null, null, item);
    }

    // Allocates and drops enough nodes to reuse any that were released.
    static function churn():Int {
        var sum = 0;
        for (i in 0...200) {
            var tree = grow(i, 5);
            sum += tree.check();
        }
        return sum;
    }

    static function childRead():Node return keepChild(grow(7, 4));

    static function keepChild(tree:Node):Node return tree.right;

    static function main() {
        var first = churn();

        var child = grow(11, 4).left;
        grow(13, 4).keepLeft();
        var viaCall = childRead();
        var grafted = grow(17, 4);
        {
            var other = grow(19, 3);
            grafted.graft(other);
        }
        var expected = [child.check(), held.check(), viaCall.check(), grafted.check()];

        if (churn() != first) throw "a released tree changed the fold";
        var after = [child.check(), held.check(), viaCall.check(), grafted.check()];
        if (after.join(",") != expected.join(",")) throw "a kept node was reused: " + after + " " + expected;
        if (expected.join(",") != [grow(11, 4).left.check(), grow(13, 4).left.check(), grow(7, 4).right.check(), grafted.check()].join(","))
            throw "a kept node holds the wrong tree";

        Sys.println("CONFORMANCE_OK");
    }
}

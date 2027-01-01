// The constructor of an imported abstract over a structure is the abstract's
// own, whatever library class has a constructor with as many arguments.
class Main {
	static function main() {
		var point = new Point(3, 4), triple = new Triple(3, 4, 5);
		if (point.sum != 7 || triple.total() != 12)
			throw point.sum + " " + triple.total();
		Sys.println("CONFORMANCE_OK");
	}
}

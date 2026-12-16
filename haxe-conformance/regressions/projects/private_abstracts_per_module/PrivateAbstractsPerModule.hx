// Same-named private abstracts of two modules are each module's own: their
// constructors, statics, inline methods and @:forward members stay apart.
class PrivateAbstractsPerModule {
	static function main() {
		var got = PartA.describe() + "|" + PartB.describe();
		if (got != "a4 AB!2 8|bn+ cde?3 twice4")
			throw got;
		Sys.println("CONFORMANCE_OK");
	}
}

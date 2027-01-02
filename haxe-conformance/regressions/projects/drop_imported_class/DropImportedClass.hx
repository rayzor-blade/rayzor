import lib.Handle;

class DropImportedClass {
	static function local():Void {
		var h = new Handle(1);
		Sys.println("made " + h.id);
	}

	static function reassigned():Void {
		var h = new Handle(2);
		h = new Handle(3);
		Sys.println("reassigned " + h.id);
	}

	static function main() {
		local();
		reassigned();
		if (Handle.log == "d1;d2;d3;")
			Sys.println("CONFORMANCE_OK");
		else
			Sys.println("FAIL " + Handle.log);
	}
}

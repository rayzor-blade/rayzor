// A property of an extern class reads and writes through that class's own
// accessors when program classes declare properties of the same name.
class Main {
	static function main() {
		var plain = new Plain(3), generic = new Generic<String>("a");
		generic.value = "b";
		if (plain.value != 3 || generic.value != "b")
			throw 'own properties: ${plain.value} ${generic.value}';
		var local = new sys.thread.Tls<Plain>();
		if (local.value != null)
			throw "an unset Tls has a value";
		local.value = plain;
		if (local.value != plain)
			throw "a Tls did not keep its value";
		if (sys.thread.Thread.current() == null)
			throw "no current thread";
		if (Plain.reads != 1 || Generic.writes != 1)
			throw 'accessors called for another class: ${Plain.reads} ${Generic.writes}';
		Sys.println("CONFORMANCE_OK");
	}
}

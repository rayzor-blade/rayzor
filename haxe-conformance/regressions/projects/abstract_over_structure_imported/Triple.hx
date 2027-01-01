abstract Triple({x:Int, y:Int, z:Int}) {
	public function new(x:Int, y:Int, z:Int)
		this = {x: x, y: y, z: z};

	public function total():Int
		return this.x + this.y + this.z;
}


// ---- 训练接口：经 RCON 的 script 命令调用 ----

// 一行：RL编号|时间|阶段|回合|能否买枪|两队胜场|每人：名字,队,存活,血,盾,x,y,z,俯仰,水平,钱,枪,弹匣,伤害,是否看得见敌人
void function RL_State( int id = 0 )
{
	string s = "RL" + id + "|" + Time() + "|" + GetGameState() + "|" + FS_SND.currentRound + "|" + ( FS_SND.buyAllowed ? 1 : 0 ) + "|" + ReturnTeamWins( TEAM_IMC ) + "," + ReturnTeamWins( TEAM_MILITIA )
	foreach ( p in GetPlayerArray() )
	{
		if ( !IsValid( p ) ) continue
		vector o = p.GetOrigin()
		vector a = p.EyeAngles()
		entity w = IsAlive( p ) ? p.GetActiveWeapon( eActiveInventorySlot.mainHand ) : null
		s += "|" + p.GetPlayerName() + "," + p.GetTeam() + "," + ( IsAlive( p ) ? 1 : 0 ) + "," + p.GetHealth() + "," + p.GetShieldHealth()
		s += "," + int( o.x ) + "," + int( o.y ) + "," + int( o.z ) + "," + int( a.x ) + "," + int( a.y ) + "," + p.p.availableMoney
		s += "," + ( IsValid( w ) ? w.GetWeaponClassName() : "-" ) + "," + ( IsValid( w ) ? w.GetWeaponPrimaryClipCount() : 0 ) + "," + int( p.p.playerDamageDealt ) + "," + ( IsValid( RL_Target( p, true ) ) ? 1 : 0 )
	}
	printt( s )
}

entity function RL_Target( entity p, bool visible )
{
	entity best = null
	float near = 99999.0
	if ( !IsAlive( p ) ) return null
	foreach ( q in GetPlayerArray_Alive() )
	{
		if ( q.GetTeam() == p.GetTeam() ) continue
		float d = Distance( p.GetOrigin(), q.GetOrigin() )
		if ( d >= near ) continue
		if ( visible && TraceLine( p.EyePosition(), q.GetWorldSpaceCenter(), [ p, q ], TRACE_MASK_SHOT, TRACE_COLLISION_GROUP_NONE ).fraction < 0.99 ) continue
		near = d
		best = q
	}
	return best
}

void function RL_Buy( string weapon )
{
	foreach ( p in GetPlayerArray() )
	{
		if ( IsValid( p ) && p.p.weapon1ref == "" ) ClientCommand_BuySNDWeapon( p, [ weapon ] )
	}
}

// 脚本陪练：看得见就对准胸口，看不见就朝最近的敌人；移动和开火仍走真实键鼠
void function RL_Bot()
{
	foreach ( p in GetPlayerArray_Alive() )
	{
		entity q = RL_Target( p, true )
		bool seen = IsValid( q )
		if ( !seen ) q = RL_Target( p, false )
		if ( !IsValid( q ) ) continue
		vector goal = q.GetWorldSpaceCenter()
		if ( !seen )  // 沿导航网格走向敌人。路径点是各多边形中心，第一个常在脚下，所以取前几个里能直接走到的最远一个
		{
			NavMesh_FindMeshPath_Result path = NavMesh_FindMeshPath( p.GetOrigin(), HULL_HUMAN, q.GetOrigin() )
			foreach ( i, point in path.points )
			{
				if ( i > 7 ) break
				if ( i < 2 || TraceHull( p.GetOrigin() + < 0, 0, 30 >, point + < 0, 0, 30 >, < -16, -16, 0 >, < 16, 16, 40 >, [ p ], TRACE_MASK_PLAYERSOLID, TRACE_COLLISION_GROUP_NONE ).fraction > 0.99 ) goal = point
			}
		}
		vector a = VectorToAngles( goal - p.EyePosition() )
		float pitch = seen ? a.x : 0.0
		p.SnapEyeAngles( < pitch, a.y, 0 > )
	}
}

// ---- 训练模式：暂停比赛循环，由训练端摆人、发枪、开菜单；致命一击只记“出局”，不会真的死亡 ----

bool function RL_Hold()
{
	if ( RLT.on ) FS_SND.endTime = Time() + 90
	return RLT.on
}

void function RL_Train( bool on )
{
	RLT.on = on
	FS_SND.buyAllowed = on
	foreach ( p in GetPlayerArray() ) RL_Info( p )
}

RLInfo function RL_Info( entity p )
{
	if ( !( p in RLT.info ) )
	{
		RLInfo fresh
		RLT.info[ p ] <- fresh
		AddEntityCallback_OnDamaged( p, RL_OnDamaged )
	}
	return RLT.info[ p ]
}

entity function RL_Player( int n )
{
	foreach ( p in GetPlayerArray() )
		if ( p.GetPlayerName() == "Player" + n ) return p
	return null
}

void function RL_OnDamaged( entity victim, var damageInfo )
{
	if ( !RLT.on ) return
	RLInfo v = RL_Info( victim )
	entity attacker = DamageInfo_GetAttacker( damageInfo )
	bool fair = !v.out && IsValid( attacker ) && attacker.IsPlayer() && attacker.GetTeam() != victim.GetTeam()
	if ( fair )
	{
		RLInfo k = RL_Info( attacker )
		fair = !k.out && k.lane == v.lane
	}
	if ( !fair )
	{
		DamageInfo_SetDamage( damageInfo, 0 )
		return
	}
	RLInfo a = RL_Info( attacker )
	float d = DamageInfo_GetDamage( damageInfo )
	float left = float( victim.GetHealth() + victim.GetShieldHealth() )
	if ( d >= left )
	{
		d = left
		v.out = true
		a.downs++
		DamageInfo_SetDamage( damageInfo, 0 )
	}
	v.taken += d
	a.dealt += d
}

// 第 n 名玩家上场（掉线重连的先复活）。team：2 或 3；lane：场地编号，不同场地之间伤害无效；gun 为空则空手
void function RL_Put( int n, int team, int lane, float x, float y, float z, float yaw, string gun )
{
	entity p = RL_Player( n )
	if ( !IsValid( p ) ) return
	if ( p.GetTeam() != team ) SetTeam( p, team )
	if ( !IsAlive( p ) )
	{
		p.p.survivedShouldSaveWeapons = true
		_HandleRespawn( p )
		p.SetMaxHealth( 100 )
		DeployAndEnableWeapons( p )
		ClearInvincible( p )
	}
	if ( !IsAlive( p ) ) return
	if ( p.GetShieldHealthMax() < 50 ) p.SetShieldHealthMax( 50 )
	RLInfo v = RL_Info( p )
	v.out = false
	v.lane = lane
	v.dealt = 0.0
	v.taken = 0.0
	v.downs = 0
	p.SetVelocity( < 0, 0, 0 > )
	p.SetOrigin( < x, y, z > )
	p.SnapEyeAngles( < 0, yaw, 0 > )
	p.SetHealth( p.GetMaxHealth() )
	p.SetShieldHealth( p.GetShieldHealthMax() )
	RL_Arm( p, gun )
}

void function RL_Out( int n, float x, float y, float z )
{
	entity p = RL_Player( n )
	if ( !IsValid( p ) ) return
	RL_Info( p ).out = true
	p.SetOrigin( < x, y, z > )
}

// 与商店里买到的同一把枪（同样的配件、无限备弹），弹匣装满
void function RL_Arm( entity p, string gun )
{
	entity old = p.GetNormalWeapon( WEAPON_INVENTORY_SLOT_PRIMARY_0 )
	if ( !IsValid( old ) || old.GetWeaponClassName() != gun )
	{
		if ( IsValid( old ) ) p.TakeWeaponByEntNow( old )
		if ( gun == "" ) return
		entity w = p.GiveWeapon( gun, WEAPON_INVENTORY_SLOT_PRIMARY_0 )
		SetupInfiniteAmmoForWeapon( p, w )
		RL_Mods( w, SURVIVAL_Loot_GetLootDataByRef( FixWeaponNameFromUpgradeLevel( gun, 1 ) ).baseMods )
		InitEntityVars( w )
		SetEntityVar( w, "weaponLockedSet", 1 )
		old = w
	}
	p.SetActiveWeaponBySlot( eActiveInventorySlot.mainHand, WEAPON_INVENTORY_SLOT_PRIMARY_0 )
	if ( gun != "mp_weapon_lstar" ) old.SetWeaponPrimaryClipCount( old.GetWeaponPrimaryClipCountMax() )  // 它没有弹匣
}

// 收走枪、发钱、打开真正的购买菜单；之后由客户端按数字键买
void function RL_Shop( int n, int money )
{
	entity p = RL_Player( n )
	if ( !IsValid( p ) ) return
	RL_Arm( p, "" )
	p.p.weapon1ref = ""
	p.p.weapon2ref = ""
	p.p.weapon1lvl = -1
	p.p.weapon2lvl = -1
	p.p.grenadesBought = 0
	p.p.availableMoney = money
	RL_Stock( n, 0, 0 )
	Remote_CallFunction_NonReplay( p, "FlowstateSND_CustomBuyMenu_Start", FS_SND.currentRound, money, 0, 0, 0, 0, false )
}

void function RL_Close( int n )
{
	entity p = RL_Player( n )
	if ( IsValid( p ) ) Remote_CallFunction_ByRef( p, "FlowstateSND_CustomBuyMenu_Stop" )
}

// 每人一段：编号,队,出局,血+盾,x,y,z,眼高,俯仰,水平,弹匣,造成,受到,击倒,看得见的敌人,看得见的队友,钱,枪,血,盾,大电,大药（看得见用编号的位表示）
void function RL_Rows( int id )
{
	array<entity> all = GetPlayerArray()
	string s = "RR" + id + "|" + format( "%.3f", Time() )  // 直接拼接只有六位有效数字，开服 2.8 小时后就只剩一位小数
	foreach ( p in all )
	{
		if ( !IsValid( p ) ) continue
		RLInfo v = RL_Info( p )
		vector o = p.GetOrigin()
		vector a = p.EyeAngles()
		int see = 0
		int near = 0
		foreach ( q in all )
		{
			if ( q == p || !IsValid( q ) || !IsAlive( p ) || !IsAlive( q ) ) continue
			RLInfo u = RL_Info( q )
			if ( u.out || v.out || ( RLT.on && u.lane != v.lane ) ) continue
			if ( TraceLine( p.EyePosition(), q.EyePosition() - < 0, 0, 15 >, [ p, q ], TRACE_MASK_SHOT, TRACE_COLLISION_GROUP_NONE ).fraction < 0.99 ) continue
			int bit = 1 << int( q.GetPlayerName().slice( 6 ) )
			if ( q.GetTeam() == p.GetTeam() ) near = near | bit
			else see = see | bit
		}
		entity w = IsAlive( p ) ? p.GetNormalWeapon( WEAPON_INVENTORY_SLOT_PRIMARY_0 ) : null
		s += format( "|%s,%d,%d,%d,%.1f,%.1f,%.1f,%.1f,%.2f,%.2f,%d,%d,%d,%d,%d,%d,%d,%s", p.GetPlayerName().slice( 6 ), p.GetTeam(), ( v.out || !IsAlive( p ) ) ? 1 : 0,
			p.GetHealth() + p.GetShieldHealth(), o.x, o.y, o.z, p.EyePosition().z - o.z, a.x, a.y, IsValid( w ) ? w.GetWeaponPrimaryClipCount() : -1,
			int( v.dealt ), int( v.taken ), v.downs, see, near, p.p.availableMoney, IsValid( w ) ? w.GetWeaponClassName() : "-" )
		s += format( ",%d,%d,%d,%d", p.GetHealth(), p.GetShieldHealth(), SURVIVAL_CountItemsInInventory( p, "health_pickup_combo_large" ), SURVIVAL_CountItemsInInventory( p, "health_pickup_health_large" ) )
	}
	printt( s )
}

// 找平地用：从 (x, y) 每隔 step 取 n 个点，返回脚下高度；头顶要空
void function RL_Ground( int id, float x, float y, float step, int n )
{
	string s = "RG" + id + "|"
	for ( int i = 0; i < n; i++ )
	{
		vector top = < x + i * step, y, 1500 >
		TraceResults t = TraceLine( top, < top.x, top.y, -2000 >, [], TRACE_MASK_PLAYERSOLID, TRACE_COLLISION_GROUP_NONE )
		s += ( t.fraction < 1.0 && t.surfaceNormal.z > 0.99 ? int( t.endPos.z ).tostring() : "x" ) + ","
	}
	printt( s )
}

void function RL_Clear( int id, vector a, vector b )
{
	printt( "RC" + id + "|" + TraceLine( a, b, [], TRACE_MASK_SHOT, TRACE_COLLISION_GROUP_NONE ).fraction )
}

// 服务端自己的假人（没有客户端和画面）：定速走、定向看、按住或松开开火
void function RL_Drive( int n, float ahead, float side, float pitch, float yaw, bool fire )
{
	entity p = RL_Player( n )
	if ( !IsValid( p ) || !IsAlive( p ) ) return
	vector a = < 0, yaw, 0 >
	vector v = AnglesToForward( a ) * ahead + AnglesToRight( a ) * side
	p.SnapEyeAngles( < pitch, yaw, 0 > )
	p.SetVelocity( < v.x, v.y, p.GetVelocity().z > )
	if ( fire ) p.BotButtonPress( IN_ATTACK )
	else p.BotButtonRelease( IN_ATTACK )
}

// 有的枪登记的配件在这个版本里不存在，直接装会让服务端停掉；逐个试，装不上的跳过
void function RL_Mods( entity w, array<string> mods )
{
	array<string> good = []
	foreach ( m in mods )
	{
		array<string> next = clone good
		next.append( m )
		try { w.SetMods( next ); good = next }
		catch ( e ) { printt( "RL 跳过配件", w.GetWeaponClassName(), m ) }
	}
	w.SetMods( good )
}

// 打药练习用：直接设成受伤状态，并清点大电、大药
void function RL_Hurt( int n, int health, int shield )
{
	entity p = RL_Player( n )
	if ( !IsValid( p ) || !IsAlive( p ) ) return
	p.SetHealth( health )
	p.SetShieldHealth( shield )
}

void function RL_Stock( int n, int batteries, int kits )
{
	entity p = RL_Player( n )
	if ( !IsValid( p ) ) return
	array<string> refs = [ "health_pickup_combo_large", "health_pickup_health_large" ]
	foreach ( i, ref in refs )
	{
		int want = i == 0 ? batteries : kits
		int have = SURVIVAL_CountItemsInInventory( p, ref )
		if ( have < want ) SURVIVAL_AddToPlayerInventory( p, ref, want - have, true )
		if ( have > want ) SURVIVAL_RemoveFromPlayerInventory( p, ref, have - want )
	}
	Remote_CallFunction_NonReplay( p, "ServerCallback_RefreshInventoryAndWeaponInfo" )
	Remote_CallFunction_NonReplay( p, "ClientCodeCallback_OnPlayerConsumableInventoryChanged", p )
}

// ---- 找路：沿导航网格的真实路线，不会穿玻璃和墙 ----

void function RL_Spot( float x, float y, float z )
{
	RLT.spots.append( < x, y, z > )
}

// 起点、途经点、终点；走不到时为空
array< vector > function RL_Path( vector a, vector b )
{
	NavMesh_FindMeshPath_Result r = NavMesh_FindMeshPath( a, HULL_HUMAN, b )
	array< vector > out = []
	if ( !r.pathFound ) return out
	out.append( a )
	foreach ( point in r.points ) out.append( point )
	out.append( b )
	return out
}

float function RL_Long( array< vector > path )
{
	float far = 0.0
	for ( int i = 1; i < path.len(); i++ ) far += Distance( path[ i - 1 ], path[ i ] )
	return path.len() ? far : -1.0
}

// 第 n 个点到其余各点的路程，走不到为 -1
void function RL_Treks( int id, int n )
{
	string s = "RT" + id + "|"
	foreach ( q in RLT.spots ) s += int( RL_Long( RL_Path( RLT.spots[ n ], q ) ) ) + ","
	printt( s )
}

// 每人一段：编号,到最近对手的路程,接下来该走到的点 x,y,z。取能直接走到的最远一个途经点
void function RL_Way( int id )
{
	string s = "RW" + id
	foreach ( p in GetPlayerArray_Alive() )
	{
		RLInfo v = RL_Info( p )
		if ( v.out ) continue
		entity q = null
		foreach ( e in GetPlayerArray_Alive() )
		{
			RLInfo u = RL_Info( e )
			if ( e.GetTeam() == p.GetTeam() || u.out || u.lane != v.lane ) continue
			if ( !IsValid( q ) || Distance( p.GetOrigin(), e.GetOrigin() ) < Distance( p.GetOrigin(), q.GetOrigin() ) ) q = e
		}
		if ( !IsValid( q ) ) continue
		array< vector > path = RL_Path( p.GetOrigin(), q.GetOrigin() )
		if ( path.len() < 2 ) continue
		vector goal = path[ 1 ]
		for ( int i = 2; i < path.len() && i < 16; i++ )
		{
			if ( Distance( p.GetOrigin(), path[ i ] ) < 40 ) { goal = path[ i ]; continue }
			if ( TraceHull( p.GetOrigin() + < 0, 0, 20 >, path[ i ] + < 0, 0, 20 >, < -16, -16, 0 >, < 16, 16, 48 >, [ p, q ], TRACE_MASK_PLAYERSOLID, TRACE_COLLISION_GROUP_NONE ).fraction > 0.99 ) goal = path[ i ]
		}
		s += format( "|%s,%.0f,%.0f,%.0f,%.0f", p.GetPlayerName().slice( 6 ), RL_Long( path ), goal.x, goal.y, goal.z )
	}
	printt( s )
}

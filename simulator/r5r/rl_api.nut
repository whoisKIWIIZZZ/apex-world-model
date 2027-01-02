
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

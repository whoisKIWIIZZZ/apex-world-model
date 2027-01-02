"""把 R5Reloaded 自带的“搜索与摧毁”(fs_snd) 改成竞技场：去掉炸弹，先赢 3 回合，超时比存活人数再比总血量。
overlay(src) 返回 {相对路径: 内容}，只放进各自的游戏目录副本，不改原件。服务端和客户端都要用同一份。"""
from pathlib import Path
V="platform/scripts/vscripts/gamemodes/fs_snd/"
PLAYLIST='''		fs_snd
		{
			inherit defaults
			vars
			{
				visible 1
				flowstate_mod_active 1
				name "Arenas 3v3"
				description "Arenas 3v3"
				abbreviation "Arenas"
				lobbytitle "Arenas 3v3"
				image worlds_edge
				video worlds_edge
				panel_image panel_worlds_edge
				max_team_size 3
				max_players 6
				min_players 0
				character_select_time_min 0
				character_select_time_max 0
				charselect_picking_delay_after_all 0
				survival_enable_squad_intro 0
				survival_enable_gladiator_intros 0
				jump_from_plane_enabled 0
				match_ending_enabled 0
				sur_circle_start_paused 1
				default_shield_hp 50
				survival_shields 1
				ground_loot_enable 0
				lootbin_loot_enable 0
				survival_infinite_ammo 1
				survival_custom_deploy 1
				survival_jumpkit_enabled 0
				survival_wallrun_enabled 0
				bleedout_enabled 0
				enable_ping_kick 0
				enable_afk_thread 0
				SND_Round_LimitTime 90
				SND_change_to_next_map_when_game_finishes 0
			}
			gamemodes { fs_snd { maps {
				mp_rr_arena_composite 1
			} } }
		}
'''
API="RL_Train RL_Hold RL_Put RL_Out RL_Shop RL_Close RL_Rows RL_Ground RL_Clear RL_Drive RL_Hurt RL_Stock RL_Spot RL_Treks RL_Way".split()
STORE="\nstruct RLInfo\n{\n	bool out = false\n	int lane = 0\n	float dealt = 0.0\n	float taken = 0.0\n	int downs = 0\n}\n\nstruct\n{\n	bool on = false\n	table< entity, RLInfo > info\n	array< vector > spots\n} RLT\n\n"
SERVER=[
 # 训练模式下比赛循环原地等待
 ("	while( Time() <= FS_SND.endTime )\n	{\n		AttackersAlive = ","	while( Time() <= FS_SND.endTime )\n	{\n		if( RL_Hold() )\n		{\n			wait 0.1\n			continue\n		}\n		AttackersAlive = "),
 ("			player.p.availableMoney = 500\n","			player.p.availableMoney = 2000\n"),  # 第一回合就够买一把冲锋枪
 ("global function _GamemodeSND_Init\n","global function _GamemodeSND_Init\nglobal function RL_State\nglobal function RL_Buy\nglobal function RL_Bot\n"+"".join(f"global function {n}\n" for n in API)),
 ("} FS_SND\n","} FS_SND\n"+STORE),
 # 等人齐
 ("		wait 5\n		\n		if(GetPlayerArray().len() < GetCurrentPlaylistVarInt( \"max_players\", 0 ))","		while( GetPlayerArray().len() < GetCurrentPlaylistVarInt( \"max_players\", 0 ) ) wait 1\n		wait 5\n		\n		if( true )"),
 ('"SEARCH AND DESTROY", "STARTING - Get six points to win"','"ARENAS", "STARTING - Win three rounds"'),
 # 不放炸弹
 ("	SetBombEntity( SpawnGenericLoot( \"snd_bomb\", pos, <0,0,0>, 1) )\n	SetBombState( bombState.ONGROUND_IDLE )\n	\n	AddHintInPlantZone()\n","	SetBombState( bombState.NONE )\n"),
 ('"ServerCallback_ToggleBombUIVisibility", true','"ServerCallback_ToggleBombUIVisibility", false'),
 ('"Plant the bomb or eliminate defenders"','"Eliminate the enemy squad"'),('"Eliminate attackers or defuse the bomb"','"Eliminate the enemy squad"'),
 # 出生朝向对面
 ("VectorToAngles( pos - player.GetOrigin() )","VectorToAngles( pos2 - player.GetOrigin() )"),("VectorToAngles( pos2 - player.GetOrigin() ) ) //Make them look to the bomb\n			player.SnapFeetToEyes()\n		}\n","VectorToAngles( pos - player.GetOrigin() ) )\n			player.SnapFeetToEyes()\n		}\n"),
 # 超时判胜
 ("savedbombstate < bombState.ONGROUND_PLANTED )\n		{\n			FS_SND.winnerTeam = Sh_GetDefenderTeam()\n","savedbombstate < bombState.ONGROUND_PLANTED )\n		{\n			int attackScore = AttackersAlive.len() * 1000\n			int defendScore = DefendersAlive.len() * 1000\n			foreach( p in AttackersAlive ) attackScore += p.GetHealth() + p.GetShieldHealth()\n			foreach( p in DefendersAlive ) defendScore += p.GetHealth() + p.GetShieldHealth()\n			FS_SND.winnerTeam = attackScore > defendScore ? Sh_GetAttackerTeam() : Sh_GetDefenderTeam()\n"),
 ('	player.GiveOffhandWeapon( "mp_ability_emote_projector", OFFHAND_EQUIPMENT )	\n',""),
 ("weaponEntity.SetMods( mods )","RL_Mods( weaponEntity, mods )",2),("givenWeapon.SetMods( mods )","RL_Mods( givenWeapon, mods )"),
 ("	player.SetMaxHealth( 75 )\n	player.SetHealth( 75 )\n	player.SetMoveSpeedScale(1)\n","	player.SetMaxHealth( 100 )\n	player.SetHealth( 100 )\n	player.SetMoveSpeedScale(1)\n"),
]
# 这个版本没有随附炸弹物品 snd_bomb，登记它会让两端脚本报错停住
SHARED=[("		file.AllMenuElements.append( menuElement  )\n","		if( menuElement.weaponref != \"mp_weapon_sniper\" ) file.AllMenuElements.append( menuElement )\n"),  # 这把枪没有数据，一买服务端就停
 ("SND_ROUNDS_TO_WIN = 6","SND_ROUNDS_TO_WIN = 3"),('SURVIVAL_CountItemsInInventory( player, "snd_bomb" )','SURVIVAL_CountItemsInInventory( player, "health_pickup_ultimate" )',5),
 # 随附的数据表里图标是字符串
 ('GetDataTableAsset( dataTable, i, GetDataTableColumnByName( dataTable, "icon" ) )','CastStringToAsset( GetDataTableString( dataTable, i, GetDataTableColumnByName( dataTable, "icon" ) ) )')]
# 关菜单后屏蔽视角、等手柄摇杆回中；鼠标等不到放行，会一直转不了头
# 菜单开着时又开一次会锁两层输入，关一次只解开一层，从此转不了头
KICK="""

// 后坐力只抬镜头，服务端的视角里没有。逐帧写进日志，训练端算标签时补上
void function RL_View()
{
	float last = 0.0
	float flushed = 0.0
	string pad = "RVPAD"
	for ( int i = 0; i < 90; i++ ) pad += ".........."
	bool quiet = true
	while ( true )
	{
		WaitFrame()
		if ( Time() - flushed > 0.5 ) // 日志攒满 4 KB 才落盘
		{
			flushed = Time()
			for ( int i = 0; i < 5; i++ ) printt( pad )
		}
		entity p = GetLocalClientPlayer()
		if ( !IsValid( p ) || !IsAlive( p ) ) continue
		vector a = p.EyeAngles()
		vector c = p.CameraAngles()
		float x = AngleNormalize( c.x - a.x )
		float y = AngleNormalize( c.y - a.y )
		bool still = fabs( x ) < 0.02 && fabs( y ) < 0.02
		if ( still && quiet && Time() - last < 0.1 ) continue
		quiet = still
		last = Time()
		printt( "RV" + p.GetPlayerName().slice( 6 ) + "|" + x + "|" + y )
	}
}
"""
CLIENT=[("	AddCallback_EntitiesDidLoad( Cl_EntitiesDidLoad )\n","	AddCallback_EntitiesDidLoad( Cl_EntitiesDidLoad )\n	thread RL_View()\n"),
 ("bool showSavedWeapons)\n{\n	EmitSoundOnEntity( GetLocalClientPlayer(), \"Music_CharacterSelect_Wattson\" )\n","bool showSavedWeapons)\n{\n	if ( file.isShowingBuyMenu ) FlowstateSND_CustomBuyMenu_Stop()\n	EmitSoundOnEntity( GetLocalClientPlayer(), \"Music_CharacterSelect_Wattson\" )\n"),
 ("		HudInputContext inputContext\n		inputContext.keyInputCallback = BuyMenuCleanup_HandleKeyInput\n		inputContext.viewInputCallback = BuyMenuCleanup_HandleViewInput\n		HudInput_PushContext( inputContext )\n","")]
LOOT=[('healthPickup.lootData = SURVIVAL_Loot_GetLootDataByRef( "snd_bomb" )','healthPickup.lootData = SURVIVAL_Loot_GetLootDataByRef( "health_pickup_health_small" )'),("	healthKitUseOrder.append(eHealthPickupType.SND_BOMB)\n","")]
USE=[("		if( Gamemode() == eGamemodes.fs_snd && itemName == \"snd_bomb\" || Gamemode() != eGamemodes.fs_snd )\n","		if( itemName != \"\" )\n"),  # 原来在这个模式里打药不扣数量
     ('bomb.lootData = SURVIVAL_Loot_GetLootDataByRef( "snd_bomb" )','bomb.lootData = SURVIVAL_Loot_GetLootDataByRef( "health_pickup_health_small" )'),
     ("	if( Gamemode() == eGamemodes.fs_snd )\n		file.consumableUseOrder.append( eConsumableType.SND_BOMB )\n","")]
# 有的枪登记的配件不存在，人死后掉落时会让服务端脚本整个停掉；装不上就掉裸枪
DROP=[("		ent.SetWeaponMods( mods )\n","		try { ent.SetWeaponMods( mods ) } catch ( badMods ) { printt( \"RL 掉落的枪不带配件\", ent ) }\n",2)]
# 越过战区边界 15 秒会被处死；竞技场里不用，否则训练时有人真死
BOUNDS=[("	if(GetGameState() != eGameState.Playing)\n		return\n","	if( GetGameState() != eGameState.Playing || Gamemode() == eGamemodes.fs_snd )\n		return\n")]
# 换枪时客户端遍历旧编号表；编号被刚飞出的子弹占用、子弹还没有脚本对象时会报错，所有客户端一起退回菜单。直接比编号，不取物体
VARS=[("				entity checkEnt = GetEntityFromEncodedEHandle( eHandle )\n				if ( ent != checkEnt )\n","				if ( ent.GetEncodedEHandle() != eHandle )\n")]
def patch(path,changes):
    raw=path.read_bytes().decode("utf-8","surrogateescape"); crlf="\r\n" in raw; s=raw.replace("\r\n","\n")
    for old,new,*n in changes:
        if s.count(old)!=(n[0] if n else 1): raise SystemExit(f"{path.name}：出现次数不对，实际 {s.count(old)} 次：{old[:60]!r}")
        s=s.replace(old,new)
    return (s.replace("\n","\r\n") if crlf else s).encode("utf-8","surrogateescape")
def overlay(src,players=6):
    api=(Path(__file__).parent/"rl_api.nut").read_bytes()
    return {V+"_gamemode_snd.nut":patch(src/(V+"_gamemode_snd.nut"),SERVER)+api,V+"cl_gamemode_snd.nut":patch(src/(V+"cl_gamemode_snd.nut"),CLIENT)+KICK.encode(),V+"sh_gamemode_snd.nut":patch(src/(V+"sh_gamemode_snd.nut"),SHARED),
            "platform/scripts/vscripts/sh_survival_loot.gnut":patch(src/"platform/scripts/vscripts/sh_survival_loot.gnut",LOOT),
            "platform/scripts/vscripts/sh_networkvars.gnut":patch(src/"platform/scripts/vscripts/sh_networkvars.gnut",VARS),
            "platform/scripts/vscripts/survival_loot.gnut":patch(src/"platform/scripts/vscripts/survival_loot.gnut",DROP),
            "platform/scripts/vscripts/mp/_base_gametype.gnut":patch(src/"platform/scripts/vscripts/mp/_base_gametype.gnut",BOUNDS),
            "platform/scripts/vscripts/weapons/mp_ability_consumable.nut":patch(src/"platform/scripts/vscripts/weapons/mp_ability_consumable.nut",USE),
            "platform/playlists_r5_patch.txt":patch(src/"platform/playlists_r5_patch.txt",[("		fs_scenarios\n		{\n			inherit defaults\n			vars\n",PLAYLIST.replace("max_players 6",f"max_players {players}")+"		fs_scenarios\n		{\n			inherit defaults\n			vars\n")])}

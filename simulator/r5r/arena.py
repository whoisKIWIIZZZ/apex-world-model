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
SERVER=[
 ("			player.p.availableMoney = 500\n","			player.p.availableMoney = 2000\n"),  # 第一回合就够买一把冲锋枪
 ("global function _GamemodeSND_Init\n","global function _GamemodeSND_Init\nglobal function RL_State\nglobal function RL_Buy\nglobal function RL_Bot\n"),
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
 ("	player.SetMaxHealth( 75 )\n	player.SetHealth( 75 )\n	player.SetMoveSpeedScale(1)\n","	player.SetMaxHealth( 100 )\n	player.SetHealth( 100 )\n	player.SetMoveSpeedScale(1)\n"),
]
# 这个版本没有随附炸弹物品 snd_bomb，登记它会让两端脚本报错停住
SHARED=[("SND_ROUNDS_TO_WIN = 6","SND_ROUNDS_TO_WIN = 3"),('SURVIVAL_CountItemsInInventory( player, "snd_bomb" )','SURVIVAL_CountItemsInInventory( player, "health_pickup_ultimate" )',5),
 # 随附的数据表里图标是字符串
 ('GetDataTableAsset( dataTable, i, GetDataTableColumnByName( dataTable, "icon" ) )','CastStringToAsset( GetDataTableString( dataTable, i, GetDataTableColumnByName( dataTable, "icon" ) ) )')]
LOOT=[('healthPickup.lootData = SURVIVAL_Loot_GetLootDataByRef( "snd_bomb" )','healthPickup.lootData = SURVIVAL_Loot_GetLootDataByRef( "health_pickup_health_small" )'),("	healthKitUseOrder.append(eHealthPickupType.SND_BOMB)\n","")]
USE=[('bomb.lootData = SURVIVAL_Loot_GetLootDataByRef( "snd_bomb" )','bomb.lootData = SURVIVAL_Loot_GetLootDataByRef( "health_pickup_health_small" )'),
     ("	if( Gamemode() == eGamemodes.fs_snd )\n		file.consumableUseOrder.append( eConsumableType.SND_BOMB )\n","")]
def patch(path,changes):
    raw=path.read_bytes().decode("utf-8","surrogateescape"); crlf="\r\n" in raw; s=raw.replace("\r\n","\n")
    for old,new,*n in changes:
        if s.count(old)!=(n[0] if n else 1): raise SystemExit(f"{path.name}：出现次数不对，实际 {s.count(old)} 次：{old[:60]!r}")
        s=s.replace(old,new)
    return (s.replace("\n","\r\n") if crlf else s).encode("utf-8","surrogateescape")
def overlay(src,players=6):
    api=(Path(__file__).parent/"rl_api.nut").read_bytes()
    return {V+"_gamemode_snd.nut":patch(src/(V+"_gamemode_snd.nut"),SERVER)+api,V+"sh_gamemode_snd.nut":patch(src/(V+"sh_gamemode_snd.nut"),SHARED),
            "platform/scripts/vscripts/sh_survival_loot.gnut":patch(src/"platform/scripts/vscripts/sh_survival_loot.gnut",LOOT),
            "platform/scripts/vscripts/weapons/mp_ability_consumable.nut":patch(src/"platform/scripts/vscripts/weapons/mp_ability_consumable.nut",USE),
            "platform/playlists_r5_patch.txt":patch(src/"platform/playlists_r5_patch.txt",[("		fs_scenarios\n		{\n			inherit defaults\n			vars\n",PLAYLIST.replace("max_players 6",f"max_players {players}")+"		fs_scenarios\n		{\n			inherit defaults\n			vars\n")])}

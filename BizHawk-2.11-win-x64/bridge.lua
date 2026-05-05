local actionFile = "action.json"
local stateFile = "state.json"
local resetFile = "reset.flag"

local framesPerAction = 8

local function fileExists(name)
    local f = io.open(name, "r")
    if f ~= nil then
        io.close(f)
        return true
    end
    return false
end

local function readAll(path)
    local f = io.open(path, "r")
    if not f then
        return nil
    end
    local content = f:read("*all")
    f:close()
    return content
end

local function writeAll(path, content)
    local f = io.open(path, "w")
    if not f then
        return
    end
    f:write(content)
    f:close()
end

local function parseAction(text)
    if not text then
        return "NONE", -1
    end

    local action = string.match(text, '"action"%s*:%s*"([A-Z_]+)"')
    local actionId = tonumber(string.match(text, '"action_id"%s*:%s*(%d+)')) or -1

    if action then
        return action, actionId
    end
    return "NONE", actionId
end

local function actionToButtons(action)
    local buttons = {}

    if action == "UP" then
        buttons["Up"] = true
    elseif action == "DOWN" then
        buttons["Down"] = true
    elseif action == "LEFT" then
        buttons["Left"] = true
    elseif action == "RIGHT" then
        buttons["Right"] = true
    elseif action == "A" then
        buttons["A"] = true
    elseif action == "B" then
        buttons["B"] = true
    elseif action == "START" then
        buttons["Start"] = true
    end

    return buttons
end

local function readGameState()
    local basePtr = memory.read_u32_le(0x5008, "IWRAM")

    if not basePtr then
        return nil
    end

    if basePtr < 0x02000000 or basePtr >= 0x02040000 then
        return nil
    end

    local ewramOffset = basePtr - 0x02000000

    local x = memory.read_u16_le(ewramOffset + 0x000, "EWRAM")
    local y = memory.read_u16_le(ewramOffset + 0x002, "EWRAM")
    local mapId = memory.read_u8(ewramOffset + 0x005, "EWRAM")

    return {
        basePtr = basePtr,
        ewramOffset = ewramOffset,
        x = x,
        y = y,
        mapId = mapId
    }
end

local function writeState(lastAction, lastActionId)
    local state = readGameState()

    if not state then
        gui.text(10, 10, "Invalid base pointer")
        return
    end

    gui.text(10, 10, string.format("base: 0x%08X", state.basePtr))
    gui.text(10, 30, "x: " .. state.x)
    gui.text(10, 50, "y: " .. state.y)
    gui.text(10, 70, "map: " .. state.mapId)

    -- Only write believable values
    if state.x < 0 or state.x > 100 then return end
    if state.y < 0 or state.y > 100 then return end
    if state.mapId < 0 or state.mapId > 20 then return end

    local json = string.format(
        '{"x": %d, "y": %d, "mapId": %d, "frame": %d, "action": "%s", "action_id": %d}',
        state.x, state.y, state.mapId
        , emu.framecount(), lastAction, lastActionId
    )

    writeAll(stateFile, json)
end

local function doResetIfRequested()
    if fileExists(resetFile) then
        savestate.loadslot(1)
        os.remove(resetFile)

        for i = 1, 5 do
            emu.frameadvance()
        end
    end
end

while true do
    doResetIfRequested()

    local actionText = readAll(actionFile)
    local action, actionId = parseAction(actionText)
    local buttons = actionToButtons(action)

    for i = 1, framesPerAction do
        joypad.set(buttons)
        emu.frameadvance()
    end

    writeState(action, actionId)
end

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
        return "NONE"
    end

    local action = string.match(text, '"action"%s*:%s*"([A-Z_]+)"')
    if action then
        return action
    end

    return "NONE"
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

    if not basePtr or basePtr < 0x02000000 or basePtr >= 0x02040000 then
        return -1, -1, -1
    end

    local ewramOffset = basePtr - 0x02000000

    local x = memory.read_u16_le(ewramOffset + 0x000, "EWRAM")
    local y = memory.read_u16_le(ewramOffset + 0x002, "EWRAM")
    local mapId = memory.read_u8(ewramOffset + 0x005, "EWRAM")

    return x, y, mapId
end

local function writeState()
    local x, y, mapId = readGameState()

    local json = string.format(
        '{"x": %d, "y": %d, "mapId": %d}',
        x, y, mapId
    )

    writeAll(stateFile, json)
end

local function doResetIfRequested()
    if fileExists(resetFile) then
        savestate.loadslot(1)
        os.remove(resetFile)
    end
end

while true do
    doResetIfRequested()

    local actionText = readAll(actionFile)
    local action = parseAction(actionText)
    local buttons = actionToButtons(action)

    for i = 1, framesPerAction do
        joypad.set(buttons)
        emu.frameadvance()
    end

    writeState()
end
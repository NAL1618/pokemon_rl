while true do
    local basePtr = memory.read_u32_le(0x5008, "IWRAM")

    local x = -1
    local y = -1
    local map = -1

    if basePtr >= 0x02000000 and basePtr < 0x02040000 then
        local ewramOffset = basePtr - 0x02000000

        x = memory.read_u16_le(ewramOffset + 0x000, "EWRAM")
        y = memory.read_u16_le(ewramOffset + 0x002, "EWRAM")
        map = memory.read_u8(ewramOffset + 0x005, "EWRAM")
    end

    gui.text(10, 10, string.format("basePtr: 0x%08X", basePtr))
    gui.text(10, 30, "x: " .. x)
    gui.text(10, 50, "y: " .. y)
    gui.text(10, 70, "map: " .. map)

    emu.frameadvance()
end
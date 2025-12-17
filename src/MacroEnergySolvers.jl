module MacroEnergySolvers

    using JuMP
    using Distributed
    using DistributedArrays
    using Pkg
    using Dates, Logging
    using CSV
    using DataFrames
    using Statistics
    using StatsBase
    using MacroEnergyTimeReduction
    using JSON3

    function include_all_in_folder(folder::AbstractString, root_path::AbstractString=@__DIR__)
        base_path = joinpath(root_path, folder)
        for (root, dirs, files) in Base.Filesystem.walkdir(base_path)
            for file in files
                if endswith(file, ".jl")
                    include(joinpath(root, file))
                end
            end
        end
        return nothing
    end    

    include_all_in_folder("benders")
    include("logging.jl")

    export benders

end
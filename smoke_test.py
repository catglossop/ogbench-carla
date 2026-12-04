#!/usr/bin/env python3
"""Drive a benchmark route with CARLA's BasicAgent to check a simulator installation."""

import argparse
import os
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from PIL import Image

from ogbench.carla.route_registry import find_route, list_routes


def animal_frame(world, camera, blueprint, image):
    """Return animal metadata when the live actor is above ground in the camera frustum."""
    height, width = image.shape[:2]
    focal_length = width / (2 * np.tan(np.deg2rad(float(camera.attributes["fov"])) / 2))
    camera_transform = camera.get_transform()
    world_to_camera = np.asarray(camera_transform.get_inverse_matrix())
    for actor in world.get_actors().filter(blueprint):
        location = actor.get_location()
        if abs(location.z - camera_transform.location.z) > 7:
            continue
        center = camera_transform.location.distance(location)
        depth, right, up, _ = world_to_camera @ [location.x, location.y, location.z, 1.0]
        if depth <= 0:
            continue
        x = width / 2 + focal_length * right / depth
        y = height / 2 - focal_length * up / depth
        if 0 <= x < width and 0 <= y < height:
            return center, f"id={actor.id} type={actor.type_id} pixel=({x:.0f}, {y:.0f}) distance={center:.1f}m"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    routes = parser.add_mutually_exclusive_group(required=True)
    routes.add_argument("--list-routes", choices=("bench2drive", "fail2drive", "all"))
    routes.add_argument("--route", help="Route name, filename, or ID")
    parser.add_argument("--adapter", type=int, default=0, help="CARLA Vulkan graphics adapter")
    parser.add_argument("--port", type=int, default=0, help="CARLA RPC port (0 selects automatically)")
    parser.add_argument("--display", type=int, default=0, help="Xvfb display number (0 selects automatically)")
    parser.add_argument("--steps", type=int, default=40, help="Maximum number of simulator ticks")
    parser.add_argument("--expect-animal", action="store_true", help="Require the route's animal in the front camera view")
    parser.add_argument("--output", type=Path, default=Path("exp/smoke"))
    args = parser.parse_args()

    if args.list_routes:
        source = None if args.list_routes == "all" else args.list_routes
        for route in list_routes(source=source):
            print(f"{route.source}\t{route.town}\t{route.scenario_name}")
        return

    if not 0 <= args.port <= 65533:
        parser.error("--port must leave room for the simulator's two streaming ports")
    if args.display < 0:
        parser.error("--display must be nonnegative")
    if args.steps < 1:
        parser.error("--steps must be positive")
    if not (Path(os.environ.get("CARLA_ROOT", "")) / "CarlaUE4.sh").is_file():
        parser.error("Set CARLA_ROOT to the directory containing CarlaUE4.sh")

    # Bench2Drive resolves its weather table relative to the working directory.
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(Path(__file__).resolve().parent)

    from ogbench.carla.carla_utils import CarlaBench2DriveWrapper, load_carla_config
    from agents.navigation.basic_agent import BasicAgent

    route = find_route(args.route)
    animal_blueprint = None
    if args.expect_animal:
        walker = ElementTree.parse(route.xml_path).find(".//scenario/walker")
        animal_blueprint = walker.get("value") if walker is not None else None
        if not animal_blueprint or not animal_blueprint.startswith("walker.animal."):
            parser.error(f"{route.scenario_name} does not specify an animal blueprint")

    config = load_carla_config()
    config.update(
        gpu_rank=args.adapter,
        port=args.port,
        x_display_num=args.display,
        checkpoint=str(output / f"{route.scenario_name}.json"),
        debug_checkpoint=str(output / f"{route.scenario_name}.txt"),
        traffic_manager_seed=0,
        max_episode_steps=args.steps,
        crash_stuck_steps=10**9,
    )
    env = CarlaBench2DriveWrapper(config, route=route.scenario_name)
    try:
        obs, _ = env.reset(seed=0)
        if not obs["image"].any():
            raise RuntimeError("The front camera returned a blank initial frame")
        ego = env._ego_actor()
        world = ego.get_world()
        world_map = world.get_map()
        closest_animal = float("inf")
        proof = None
        if animal_blueprint:
            camera = next(
                sensor for sensor in env.evaluator.manager._agent_wrapper._sensors_list
                if sensor.type_id == "sensor.camera.rgb"
            )
        driver = BasicAgent(ego, target_speed=20)
        driver.set_global_plan([
            (world_map.get_waypoint(transform.location), option)
            for transform, option in env.evaluator.route_scenario.route
        ])

        for step in range(1, args.steps + 1):
            control = driver.run_step()
            action = np.array([control.throttle - control.brake, control.steer], dtype=np.float32)
            obs, reward, terminated, truncated, info = env.step(action)
            if info.get("error") or not np.isfinite(reward) or not obs["image"].any():
                raise RuntimeError(f"Invalid simulator result on tick {step}: {info.get('error')}")
            if animal_blueprint and not (terminated or truncated):
                match = animal_frame(world, camera, animal_blueprint, obs["image_viz"])
                if match and match[0] < closest_animal:
                    closest_animal, proof = match
                    Image.fromarray(obs["image_viz"]).save(output / f"{route.scenario_name}-animal.jpg")
            if terminated or truncated:
                break
        if animal_blueprint:
            if proof is None:
                raise RuntimeError(f"No live {animal_blueprint} entered the front camera view")
            print(f"Live animal in camera frustum: {proof}")
        Image.fromarray(obs["image_viz"]).save(output / f"{route.scenario_name}.jpg")
        print(f"{route.source} {route.scenario_name} ({route.town}): {step} valid camera/control ticks")
    finally:
        env.close()


if __name__ == "__main__":
    main()

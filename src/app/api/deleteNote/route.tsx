import { db } from "@/lib/db";
import { $notes } from "@/lib/db/schema";
import { auth } from "@clerk/nextjs/server";
import { and, eq } from "drizzle-orm";
import { NextResponse } from "next/server";

export async function POST(req: Request) {
    const { userId } = await auth();
    if (!userId) {
        return new NextResponse("Unauthorized", { status: 401 });
    }

    const { noteId } = await req.json();
    const id = parseInt(noteId);
    if (!noteId || Number.isNaN(id)) {
        return new NextResponse("Invalid noteId", { status: 400 });
    }

    const deleted = await db.delete($notes).where(
        and(
            eq($notes.id, id),
            eq($notes.userId, userId)
        )
    ).returning({ deletedId: $notes.id });

    if (deleted.length === 0) {
        return new NextResponse("Not found", { status: 404 });
    }

    return new NextResponse('ok', { status: 200 });
}
